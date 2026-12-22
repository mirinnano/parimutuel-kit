# hash-ledger

An append-only log in SQLite. Each entry stores the digest of the entry before it, so edits, deletions and reorderings show up in `verify`.

```rust
use hash_ledger::{HeadCheck, Ledger};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join("hash-ledger-readme-example.sqlite");
    let _ = std::fs::remove_file(&path);
    let mut ledger = Ledger::open(&path, "forecasts")?;

    // All entries have deadline 1_700_000_000; each append passes its own clock reading.
    ledger.append("race-001", 1_700_000_000, 1_699_999_000, b"win: horse 3")?;
    ledger.append("race-002", 1_700_000_000, 1_699_999_100, b"win: horse 7")?;
    let saved_head = ledger.head()?;

    ledger.append("race-003", 1_700_000_000, 1_699_999_200, b"win: horse 1")?;
    assert!(ledger.verify()?.ok);
    assert_eq!(ledger.verify_against(&saved_head)?, HeadCheck::Found { later_rows: 1 });

    // A write at or after the deadline, and a second write to the same key, are refused.
    assert!(ledger.append("race-004", 1_700_000_000, 1_700_000_000, b"late").is_err());
    assert!(ledger.append("race-001", 1_700_000_000, 1_699_999_000, b"again").is_err());

    drop(ledger);
    let _ = std::fs::remove_file(&path);
    Ok(())
}
```

## Behaviour

- `append(key, deadline, now, payload)` fails with `Error::Late` when `now >= deadline`, and with `Error::Duplicate` when the key exists in the same namespace. The first write is kept. A refused append leaves no row.
- Each append runs in an `IMMEDIATE` transaction, so writers sharing a file cannot fork the chain.
- The digest covers namespace, previous digest, key, deadline, time and payload. Every field has an 8-byte length prefix.
- `verify` walks the chain and reports the first key whose link or digest does not match.
- `verify_against(head)` tells whether a head you saved is still in the chain. It is the only check that catches removal of the last rows.

## Limits

- Anyone who can rewrite the whole file can rebuild a valid chain. `verify` cannot detect that. Only a head stored somewhere else proves older rows.
- The clock is supplied by the caller. The crate does not check that it is correct.
- `verify` and `verify_against` read every row into memory. Keep ledgers to a size that fits.
- Digests use SHA-256 and carry a format tag (`hash-ledger/v1`). Changing a digested field requires a new tag.
