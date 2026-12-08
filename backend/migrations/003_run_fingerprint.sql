-- Runs gain a per-dataset deterministic fingerprint so the same batch cannot be
-- re-queued under a different key (or by a different caller) and review basis is kept.
ALTER TABLE runs ADD COLUMN request_fingerprint char(64);
CREATE UNIQUE INDEX runs_batch_fingerprint ON runs (dataset_id, request_fingerprint)
    WHERE request_fingerprint IS NOT NULL;
