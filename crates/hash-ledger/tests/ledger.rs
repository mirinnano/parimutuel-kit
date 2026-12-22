use hash_ledger::{Error, HeadCheck, Ledger};
use rusqlite::Connection;
use std::path::PathBuf;

/// A database file that is removed on drop.
struct TempDb(PathBuf);

impl TempDb {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "hash-ledger-test-{}-{}.sqlite",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_file(&path);
        TempDb(path)
    }

    fn raw(&self) -> Connection {
        Connection::open(&self.0).unwrap()
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(self.0.with_extension("sqlite-journal"));
    }
}

const DEADLINE: i64 = 2_000;
const NOW: i64 = 1_000;

/// Keys k1..k5, each with payload "payload N".
fn five_rows(db: &TempDb) -> Ledger {
    let mut ledger = Ledger::open(&db.0, "ns").unwrap();
    for i in 1..=5 {
        ledger
            .append(
                &format!("k{i}"),
                DEADLINE,
                NOW,
                format!("payload {i}").as_bytes(),
            )
            .unwrap();
    }
    ledger
}

#[test]
fn clean_chain_verifies_and_reads_back() {
    let db = TempDb::new("clean");
    let ledger = five_rows(&db);
    let v = ledger.verify().unwrap();
    assert!(v.ok);
    assert_eq!(v.rows, 5);
    assert_eq!(v.head, ledger.head().unwrap());
    let row = ledger.get("k3").unwrap().unwrap();
    assert_eq!(row.payload, b"payload 3".to_vec());
    assert_eq!(row.deadline_unix, DEADLINE);
    assert_eq!(row.written_unix, NOW);
    assert!(ledger.get("missing").unwrap().is_none());
}

#[test]
fn edited_payload_is_reported_at_that_key() {
    let db = TempDb::new("edit_payload");
    let ledger = five_rows(&db);
    db.raw()
        .execute(
            "UPDATE entries SET body = ?1 WHERE key = 'k3'",
            [b"changed".as_slice()],
        )
        .unwrap();
    let v = ledger.verify().unwrap();
    assert!(!v.ok);
    assert_eq!(v.first_broken_key.as_deref(), Some("k3"));
}

#[test]
fn edited_deadline_is_reported_at_that_key() {
    let db = TempDb::new("edit_deadline");
    let ledger = five_rows(&db);
    db.raw()
        .execute(
            "UPDATE entries SET deadline_unix = deadline_unix + 1 WHERE key = 'k2'",
            [],
        )
        .unwrap();
    assert_eq!(
        ledger.verify().unwrap().first_broken_key.as_deref(),
        Some("k2")
    );
}

#[test]
fn edited_written_time_is_reported_at_that_key() {
    let db = TempDb::new("edit_time");
    let ledger = five_rows(&db);
    db.raw()
        .execute(
            "UPDATE entries SET written_unix = written_unix - 1 WHERE key = 'k4'",
            [],
        )
        .unwrap();
    assert_eq!(
        ledger.verify().unwrap().first_broken_key.as_deref(),
        Some("k4")
    );
}

#[test]
fn renamed_key_is_reported() {
    let db = TempDb::new("edit_key");
    let ledger = five_rows(&db);
    db.raw()
        .execute("UPDATE entries SET key = 'k3x' WHERE key = 'k3'", [])
        .unwrap();
    assert_eq!(
        ledger.verify().unwrap().first_broken_key.as_deref(),
        Some("k3x")
    );
}

#[test]
fn deleted_middle_row_is_reported_at_the_row_after_it() {
    let db = TempDb::new("delete_middle");
    let ledger = five_rows(&db);
    db.raw()
        .execute("DELETE FROM entries WHERE key = 'k3'", [])
        .unwrap();
    let v = ledger.verify().unwrap();
    assert!(!v.ok);
    assert_eq!(v.first_broken_key.as_deref(), Some("k4"));
}

#[test]
fn swapped_positions_are_reported() {
    let db = TempDb::new("reorder");
    let ledger = five_rows(&db);
    {
        let conn = db.raw();
        // Move k2 out of the way first: position is UNIQUE, so a direct swap would collide.
        conn.execute("UPDATE entries SET position = -1 WHERE key = 'k2'", [])
            .unwrap();
        conn.execute("UPDATE entries SET position = 2 WHERE key = 'k3'", [])
            .unwrap();
        conn.execute("UPDATE entries SET position = 3 WHERE key = 'k2'", [])
            .unwrap();
    }
    let v = ledger.verify().unwrap();
    assert!(!v.ok);
    assert_eq!(v.first_broken_key.as_deref(), Some("k3"));
}

#[test]
fn removed_trailing_rows_pass_verify_but_not_verify_against() {
    let db = TempDb::new("truncate");
    let mut ledger = Ledger::open(&db.0, "ns").unwrap();
    for i in 1..=3 {
        ledger
            .append(&format!("k{i}"), DEADLINE, NOW, b"x")
            .unwrap();
    }
    let saved = ledger.head().unwrap();
    for i in 4..=5 {
        ledger
            .append(&format!("k{i}"), DEADLINE, NOW, b"x")
            .unwrap();
    }
    db.raw()
        .execute("DELETE FROM entries WHERE key IN ('k4', 'k5')", [])
        .unwrap();

    let v = ledger.verify().unwrap();
    assert!(v.ok, "a chain cut at the end is still a valid chain");
    assert_eq!(v.rows, 3);
    assert_eq!(
        ledger.verify_against(&saved).unwrap(),
        HeadCheck::Found { later_rows: 0 }
    );
    assert_eq!(
        ledger.verify_against("not-a-head").unwrap(),
        HeadCheck::Missing
    );
}

#[test]
fn verify_against_counts_rows_after_the_saved_head() {
    let db = TempDb::new("known_head");
    let ledger = five_rows(&db);
    let at_k2: String = db
        .raw()
        .query_row("SELECT digest FROM entries WHERE key = 'k2'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(
        ledger.verify_against(&at_k2).unwrap(),
        HeadCheck::Found { later_rows: 3 }
    );
    assert_eq!(
        ledger.verify_against(&ledger.head().unwrap()).unwrap(),
        HeadCheck::Found { later_rows: 0 }
    );
}

#[test]
fn verify_against_reports_a_broken_chain_first() {
    let db = TempDb::new("known_broken");
    let ledger = five_rows(&db);
    let head = ledger.head().unwrap();
    db.raw()
        .execute("UPDATE entries SET body = x'00' WHERE key = 'k1'", [])
        .unwrap();
    assert_eq!(
        ledger.verify_against(&head).unwrap(),
        HeadCheck::BrokenChain {
            first_broken_key: "k1".into()
        }
    );
}

#[test]
fn empty_ledger_verifies_and_its_head_is_found() {
    let db = TempDb::new("empty");
    let ledger = Ledger::open(&db.0, "ns").unwrap();
    let v = ledger.verify().unwrap();
    assert!(v.ok);
    assert_eq!(v.rows, 0);
    assert_eq!(v.head, ledger.head().unwrap());
    assert_eq!(
        ledger.verify_against(&v.head).unwrap(),
        HeadCheck::Found { later_rows: 0 }
    );
}

#[test]
fn late_appends_are_refused_and_write_nothing() {
    let db = TempDb::new("late");
    let mut ledger = Ledger::open(&db.0, "ns").unwrap();
    assert!(
        matches!(
            ledger.append("a", 1_000, 1_000, b"x"),
            Err(Error::Late { .. })
        ),
        "now == deadline is late"
    );
    assert!(matches!(
        ledger.append("a", 1_000, 1_001, b"x"),
        Err(Error::Late { .. })
    ));
    assert_eq!(ledger.verify().unwrap().rows, 0);
    assert!(ledger.append("a", 1_000, 999, b"x").is_ok());
}

#[test]
fn duplicate_key_is_refused_and_first_write_is_kept() {
    let db = TempDb::new("dup");
    let mut ledger = Ledger::open(&db.0, "ns").unwrap();
    ledger.append("a", DEADLINE, NOW, b"first").unwrap();
    let head_before = ledger.head().unwrap();
    match ledger.append("a", DEADLINE, NOW, b"second") {
        Err(Error::Duplicate { key }) => assert_eq!(key, "a"),
        other => panic!("expected Duplicate, got {other:?}"),
    }
    assert_eq!(ledger.get("a").unwrap().unwrap().payload, b"first".to_vec());
    assert_eq!(ledger.head().unwrap(), head_before);
    assert!(ledger.verify().unwrap().ok);
}

#[test]
fn namespaces_in_one_file_have_separate_chains() {
    let db = TempDb::new("namespaces");
    let mut a = Ledger::open(&db.0, "a").unwrap();
    let mut b = Ledger::open(&db.0, "b").unwrap();
    a.append("k", DEADLINE, NOW, b"1").unwrap();
    b.append("k", DEADLINE, NOW, b"2").unwrap();
    assert_eq!(a.get("k").unwrap().unwrap().payload, b"1".to_vec());
    assert_eq!(b.get("k").unwrap().unwrap().payload, b"2".to_vec());
    assert!(a.verify().unwrap().ok && b.verify().unwrap().ok);
    assert_ne!(a.head().unwrap(), b.head().unwrap());
}

#[test]
fn two_writers_append_200_rows_into_one_valid_chain() {
    let db = TempDb::new("threads");
    let path = db.0.clone();
    drop(Ledger::open(&path, "ns").unwrap());
    let writers: Vec<_> = (0..2)
        .map(|t| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut ledger = Ledger::open(&path, "ns").unwrap();
                for i in 0..100 {
                    ledger
                        .append(
                            &format!("t{t}-{i}"),
                            DEADLINE,
                            NOW,
                            format!("{t}:{i}").as_bytes(),
                        )
                        .unwrap();
                }
            })
        })
        .collect();
    for w in writers {
        w.join().unwrap();
    }
    let v = Ledger::open(&path, "ns").unwrap().verify().unwrap();
    assert!(v.ok, "a forked chain would fail verification");
    assert_eq!(v.rows, 200);
}

#[test]
fn same_text_split_differently_gives_different_digests() {
    let d1 = TempDb::new("boundary_ns_1");
    let d2 = TempDb::new("boundary_ns_2");
    let digest = |db: &TempDb, ns: &str, key: &str, payload: &[u8]| {
        let mut ledger = Ledger::open(&db.0, ns).unwrap();
        ledger.append(key, DEADLINE, NOW, payload).unwrap().hash
    };
    // namespace "ab" + key "c" versus namespace "a" + key "bc". The length-prefix boundary itself is covered by a unit test in src/lib.rs.
    assert_ne!(digest(&d1, "ab", "c", b"x"), digest(&d2, "a", "bc", b"x"));
    let d3 = TempDb::new("boundary_payload_1");
    let d4 = TempDb::new("boundary_payload_2");
    // key "ab" + payload "c" versus key "a" + payload "bc"
    assert_ne!(digest(&d3, "ns", "ab", b"c"), digest(&d4, "ns", "a", b"bc"));
}
