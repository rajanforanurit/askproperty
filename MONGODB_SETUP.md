# MongoDB setup

## 1. App Service settings

| Setting | Required | Meaning |
| --- | --- | --- |
| `MONGODB_URI` | yes | Connection string (`mongodb+srv://user:password@host/...`). Percent-encode special characters in the password. |
| `MONGODB_DB` | no | Database name. Default: the one in the connection string, otherwise `askhighmark`. |
| `INTERACTION_RETENTION_DAYS` | no | Delete interactions after this many days. Default `0` = keep. |
| `INTERACTION_INLINE_MAX_KB` | no | Larger responses are stored complete but gzip-compressed. Default `1500`. |
| `MONGO_SPOOL_DIR` | no | Where records wait while MongoDB is down. Default on Azure: `/home/data/askhighmark/mongo-spool`. |

The MongoDB user needs the `readWrite` role on the database. In Atlas, add the App Service **outbound IP addresses**
under Network Access.

`SAVECHAT_URI` is only for an http(s) address. If it holds a MongoDB connection string, that is used as `MONGODB_URI`.

## 2. Check it

    curl -H "x-secret-key: <SECRET_KEY>" https://<app>/admin/mongo-check

This connects, writes a test record, reads it back and deletes it. If something is wrong it names the failing step and
the likely cause. `/health` shows a short status under `mongodb`, including `waiting_on_disk`.

## 3. What is stored

`interactions`: one document per question.

| Field | Content |
| --- | --- |
| `request_id` (= `_id`) | Unique id. Its first 8 characters are the "reference" shown to users with an unexpected error. |
| `user_query`, `user_id`, `session_id` | Exact question, who asked, which conversation |
| `response` | Complete response (`response_gzip` holds it when very large) |
| `status`, `result_code` | `success` / `failed`; for a success also `answered`, `no_results`, `not_understood`, ... |
| `error` | Message, type, cause, traceback, failed step, HTTP status, the AI provider's own error |
| `requested_at`, `completed_at`, `processing_ms`, `steps_ms` | When (UTC), how long, and how long each step took |
| `model` | Model name, its raw output, tokens |
| `attempts` | Every try of this question (automatic retries do not create a second document) |
| `source` | `backend`, or `client` for questions only the visual knows about (cached answer, no connection) |

`conversations`: one document per conversation in the History tab, with all its questions and answers. The tab lists the
newest `HISTORY_MAX_CONVERSATIONS` (default 50) per user; older ones stay in MongoDB. Deleting a conversation in the tab
erases its content here. Its questions stay in `interactions`.

`saved_responses`: one document per response saved with the Save button; saving it again updates it.

History and saved responses that earlier versions kept in files are imported automatically within a minute or so of the first
start with `MONGODB_URI` set. The original files are moved to `/home/data/askhighmark/history-imported` as a backup and can be
deleted once you have checked the result.

Useful filters in Compass or Atlas:

    { status: "failed" }                          sort { requested_at: -1 }
    { result_code: "not_understood" }
    { processing_ms: { $gt: 10000 } }
    { user_id: "someone@company.com" }

Requests with a wrong `x-secret-key` are not stored: anyone on the internet can send those.
