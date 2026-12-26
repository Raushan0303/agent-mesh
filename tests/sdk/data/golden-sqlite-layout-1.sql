BEGIN TRANSACTION;
CREATE TABLE leases (
            run_id TEXT PRIMARY KEY,
            holder TEXT,
            epoch INTEGER NOT NULL CHECK (epoch >= 1),
            expires_at REAL NOT NULL
        ) WITHOUT ROWID;
INSERT INTO "leases" VALUES('golden-ended',NULL,1,1798280384.8217118);
INSERT INTO "leases" VALUES('golden-waits',NULL,1,1798280384.7769091);
CREATE TABLE records (
            run_id TEXT NOT NULL,
            seq INTEGER NOT NULL CHECK (seq >= 0),
            v INTEGER NOT NULL,
            at REAL,
            event_json TEXT NOT NULL,
            PRIMARY KEY (run_id, seq)
        );
INSERT INTO "records" VALUES('golden-waits',0,1,1798280384.7450581,'{"type":"run_started","run_id":"golden-waits","input":"Email Ada.","model":"fake","fingerprint":"8350ffc0fbf603050f3cfc0951e3bd7022d4713fb43985c7823c8fc3e4031b45","nonce":"efbaad02b52b4e66bdd1f9391dec5ce1","system":null,"limits":{"max_turns":10,"budget_usd":null,"loop_limit":3}}');
INSERT INTO "records" VALUES('golden-waits',1,1,1798280384.7551942,'{"type":"model_requested","turn":1,"reserved_usd":null,"attempt_id":"ebed52932f674abca051ecec9936a32f"}');
INSERT INTO "records" VALUES('golden-waits',2,1,1798280384.761781,'{"type":"model_responded","turn":1,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","name":"send_email","arguments":"{\"to\": \"ada@example.com\"}"}],"refusal":null,"provider_state":null},"usage":{"input_tokens":0,"output_tokens":0,"cache_read_tokens":0,"cache_write_tokens":0},"cost_usd":null,"finish_reason":"tool_calls","model":null,"latency_ms":0.12745799904223531,"prefix_hash":"812acb6454dee9699741fab5b1b8fe85a497d515a1d5a3ec8e4e6ccc1a9750e8","cache_safe":true,"lost_attempts":0}');
INSERT INTO "records" VALUES('golden-waits',3,1,1798280384.769134,'{"type":"approval_requested","turn":1,"call":{"id":"c1","name":"send_email","arguments":"{\"to\": \"ada@example.com\"}"}}');
INSERT INTO "records" VALUES('golden-ended',0,1,1798280384.7903318,'{"type":"run_started","run_id":"golden-ended","input":"Say done.","model":"fake","fingerprint":"8350ffc0fbf603050f3cfc0951e3bd7022d4713fb43985c7823c8fc3e4031b45","nonce":"988d15085c9c424d9d7877ff64f8b8f3","system":null,"limits":{"max_turns":10,"budget_usd":null,"loop_limit":3}}');
INSERT INTO "records" VALUES('golden-ended',1,1,1798280384.795399,'{"type":"model_requested","turn":1,"reserved_usd":null,"attempt_id":"b8f52948f97543b6bdc537d6b0771960"}');
INSERT INTO "records" VALUES('golden-ended',2,1,1798280384.8038242,'{"type":"model_responded","turn":1,"message":{"role":"assistant","content":"done","tool_calls":[],"refusal":null,"provider_state":null},"usage":{"input_tokens":0,"output_tokens":0,"cache_read_tokens":0,"cache_write_tokens":0},"cost_usd":null,"finish_reason":"stop","model":null,"latency_ms":0.04199999966658652,"prefix_hash":"812acb6454dee9699741fab5b1b8fe85a497d515a1d5a3ec8e4e6ccc1a9750e8","cache_safe":true,"lost_attempts":0}');
INSERT INTO "records" VALUES('golden-ended',3,1,1798280384.812372,'{"type":"run_finished","stop_reason":"answer","answer":"done","error":null}');
CREATE TABLE schema_version (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            version INTEGER NOT NULL
        );
INSERT INTO "schema_version" VALUES(1,1);
COMMIT;
PRAGMA application_id=1835821676;
