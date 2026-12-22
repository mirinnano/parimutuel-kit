#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::Path;
use std::time::Duration;

/// Changing the digested fields requires bumping this, so old digests stay checkable.
const FORMAT: &str = "hash-ledger/v1";
/// Head of an empty ledger. Not hex, so it cannot equal a digest.
const START: &str = "hash-ledger/v1/start";
const CREATE_TABLE: &str = "CREATE TABLE IF NOT EXISTS entries (
    position INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    deadline_unix INTEGER NOT NULL,
    written_unix INTEGER NOT NULL,
    body BLOB NOT NULL,
    link TEXT NOT NULL,
    digest TEXT NOT NULL,
    UNIQUE (namespace, key)
)";
const SELECT_ENTRY: &str =
    "SELECT position, key, deadline_unix, written_unix, body, link, digest FROM entries";

#[derive(Debug)]
pub enum Error {
    /// `now_unix` was at or after `deadline_unix`.
    Late {
        deadline_unix: i64,
        now_unix: i64,
    },
    /// The key already exists in this namespace. The first write is kept.
    Duplicate {
        key: String,
    },
    Sqlite(rusqlite::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Late {
                deadline_unix,
                now_unix,
            } => write!(f, "deadline {deadline_unix} has passed (now {now_unix})"),
            Error::Duplicate { key } => write!(f, "key already exists: {key}"),
            Error::Sqlite(e) => write!(f, "sqlite error: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Sqlite(e) => Some(e),
            _ => None,
        }
    }
}

impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Sqlite(e)
    }
}

/// Returned by a successful `append`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Receipt {
    pub position: i64,
    /// Digest of the new entry, and the head of the chain after this append.
    pub hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub position: i64,
    pub key: String,
    pub deadline_unix: i64,
    pub written_unix: i64,
    pub payload: Vec<u8>,
    /// Digest of the entry before this one (`START` for the first entry).
    pub prev_hash: String,
    pub hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verification {
    pub rows: u64,
    /// True when every link and digest checks out.
    pub ok: bool,
    /// Key of the first entry that failed, in position order.
    pub first_broken_key: Option<String>,
    /// Digest of the last entry, or the start marker when empty.
    pub head: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeadCheck {
    /// The head is in the chain, with `later_rows` entries after it.
    Found { later_rows: u64 },
    /// The head is not in the chain: rows were removed or the chain was rebuilt.
    Missing,
    /// The chain is broken, so the position of the head cannot be trusted.
    BrokenChain { first_broken_key: String },
}

/// One namespace of a ledger. Several namespaces can share a file; each has its own chain.
pub struct Ledger {
    conn: Connection,
    namespace: String,
}

impl Ledger {
    /// Opens or creates the file. Waits up to 10 seconds for another writer.
    pub fn open(path: impl AsRef<Path>, namespace: &str) -> Result<Self, Error> {
        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_secs(10))?;
        conn.execute_batch(CREATE_TABLE)?;
        Ok(Self {
            conn,
            namespace: namespace.to_owned(),
        })
    }

    /// Appends an entry. Times are Unix seconds supplied by the caller.
    pub fn append(
        &mut self,
        key: &str,
        deadline_unix: i64,
        now_unix: i64,
        payload: &[u8],
    ) -> Result<Receipt, Error> {
        if now_unix >= deadline_unix {
            return Err(Error::Late {
                deadline_unix,
                now_unix,
            });
        }
        // IMMEDIATE takes the write lock before the head is read, so two writers
        // cannot both link to the same predecessor.
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let taken: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM entries WHERE namespace = ?1 AND key = ?2)",
            params![self.namespace, key],
            |r| r.get(0),
        )?;
        if taken {
            return Err(Error::Duplicate {
                key: key.to_owned(),
            });
        }
        let link = head_of(&tx, &self.namespace)?;
        let digest = digest_of(
            &self.namespace,
            &link,
            key,
            deadline_unix,
            now_unix,
            payload,
        );
        tx.execute(
            "INSERT INTO entries (namespace, key, deadline_unix, written_unix, body, link, digest)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                self.namespace,
                key,
                deadline_unix,
                now_unix,
                payload,
                link,
                digest
            ],
        )?;
        let position = tx.last_insert_rowid();
        tx.commit()?;
        Ok(Receipt {
            position,
            hash: digest,
        })
    }

    pub fn get(&self, key: &str) -> Result<Option<Row>, Error> {
        let sql = format!("{SELECT_ENTRY} WHERE namespace = ?1 AND key = ?2");
        Ok(self
            .conn
            .query_row(&sql, params![self.namespace, key], row_from_sql)
            .optional()?)
    }

    /// Current head. Does not check the chain; use `verify` for that.
    pub fn head(&self) -> Result<String, Error> {
        head_of(&self.conn, &self.namespace)
    }

    /// Walks the whole chain from the first entry.
    pub fn verify(&self) -> Result<Verification, Error> {
        let (rows, first_broken_key) = self.read_chain()?;
        let head = rows
            .last()
            .map_or_else(|| START.to_owned(), |r| r.hash.clone());
        Ok(Verification {
            rows: u64::try_from(rows.len()).unwrap_or(u64::MAX),
            ok: first_broken_key.is_none(),
            first_broken_key,
            head,
        })
    }

    /// Checks a head saved earlier. Catches removal of trailing entries,
    /// which `verify` cannot see.
    pub fn verify_against(&self, known_head: &str) -> Result<HeadCheck, Error> {
        let (rows, first_broken_key) = self.read_chain()?;
        if let Some(first_broken_key) = first_broken_key {
            return Ok(HeadCheck::BrokenChain { first_broken_key });
        }
        if known_head == START {
            return Ok(HeadCheck::Found {
                later_rows: u64::try_from(rows.len()).unwrap_or(u64::MAX),
            });
        }
        Ok(match rows.iter().rposition(|r| r.hash == known_head) {
            Some(i) => HeadCheck::Found {
                later_rows: u64::try_from(rows.len() - 1 - i).unwrap_or(u64::MAX),
            },
            None => HeadCheck::Missing,
        })
    }

    /// Returns all rows in position order, and the key of the first row whose link or digest is wrong.
    fn read_chain(&self) -> Result<(Vec<Row>, Option<String>), Error> {
        let sql = format!("{SELECT_ENTRY} WHERE namespace = ?1 ORDER BY position");
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt
            .query_map([self.namespace.as_str()], row_from_sql)?
            .collect::<Result<Vec<_>, _>>()?;
        let mut expected_link = START.to_owned();
        let mut first_broken = None;
        for r in &rows {
            let linked = r.prev_hash == expected_link;
            let intact = digest_of(
                &self.namespace,
                &r.prev_hash,
                &r.key,
                r.deadline_unix,
                r.written_unix,
                &r.payload,
            ) == r.hash;
            if (!linked || !intact) && first_broken.is_none() {
                first_broken = Some(r.key.clone());
            }
            expected_link = r.hash.clone();
        }
        Ok((rows, first_broken))
    }
}

fn row_from_sql(r: &rusqlite::Row<'_>) -> rusqlite::Result<Row> {
    Ok(Row {
        position: r.get(0)?,
        key: r.get(1)?,
        deadline_unix: r.get(2)?,
        written_unix: r.get(3)?,
        payload: r.get(4)?,
        prev_hash: r.get(5)?,
        hash: r.get(6)?,
    })
}

fn head_of(conn: &Connection, namespace: &str) -> Result<String, Error> {
    let last: Option<String> = conn
        .query_row(
            "SELECT digest FROM entries WHERE namespace = ?1 ORDER BY position DESC LIMIT 1",
            [namespace],
            |r| r.get(0),
        )
        .optional()?;
    Ok(last.unwrap_or_else(|| START.to_owned()))
}

/// Each field is written with an 8-byte length prefix, so moving bytes from one field
/// to the next changes the input.
fn digest_of(
    namespace: &str,
    link: &str,
    key: &str,
    deadline_unix: i64,
    written_unix: i64,
    payload: &[u8],
) -> String {
    let fields: [&[u8]; 7] = [
        FORMAT.as_bytes(),
        namespace.as_bytes(),
        link.as_bytes(),
        key.as_bytes(),
        &deadline_unix.to_be_bytes(),
        &written_unix.to_be_bytes(),
        payload,
    ];
    let mut sha = Sha256::new();
    for field in fields {
        sha.update((field.len() as u64).to_be_bytes());
        sha.update(field);
    }
    sha.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_prefix_separates_adjacent_fields() {
        assert_ne!(
            digest_of("ab", "", "c", 1, 1, b""),
            digest_of("a", "", "bc", 1, 1, b"")
        );
    }

    #[test]
    fn digest_depends_on_deadline() {
        assert_ne!(
            digest_of("ns", START, "k", 10, 1, b"x"),
            digest_of("ns", START, "k", 11, 1, b"x")
        );
    }
}
