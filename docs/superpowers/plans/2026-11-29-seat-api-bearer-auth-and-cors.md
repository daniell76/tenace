# Conductor Plan: Seat Robot API Bearer Auth, CORS Preflight & Seat-Only Mode (`v0.5.4`)

## Goal
Meet Brill Bridge Challenge's exact browser-runner and security requirements on `tenace-brill`:
1. **CORS on every Seat Robot API response (including errors):**
   - Attach `Access-Control-Allow-Origin: *` to every response for `/seat`, `/seat/`, `/seat/*`, `/bid`, `/lead`, `/play` — including `400`, `401`, `403`, `422`, `500`, `502` error responses.
2. **Preflight `OPTIONS` handling (unauthenticated):**
   - Respond to `OPTIONS` on any Seat Robot API path (`/seat`, `/seat/`, `/seat/*`, `/bid`, `/lead`, `/play`) with HTTP **`204 No Content`** and headers:
     - `Access-Control-Allow-Origin: *`
     - `Access-Control-Allow-Headers: Authorization`
     - `Access-Control-Allow-Methods: GET`
   - Must succeed **without** an `Authorization` token.
3. **Static Bearer Token Auth (`TENACE_SEAT_API_TOKEN`):**
   - Add optional `seat_api_token: str | None = None` to `create_app()` (defaulting to env `TENACE_SEAT_API_TOKEN`).
   - When configured, every non-`OPTIONS` request to Seat Robot API routes requires `Authorization: Bearer <token>` (constant-time `hmac.compare_digest`), returning `401` (missing/malformed header) or `403` (wrong token) JSON `{"error": "..."}` with `Access-Control-Allow-Origin: *`.
4. **Seat-Only Lock-Down Mode (`TENACE_SEAT_API_ONLY`):**
   - Add optional `seat_api_only: bool | None = None` to `create_app()` (defaulting to env `TENACE_SEAT_API_ONLY` in `{"1", "true", "yes"}`).
   - When enabled, non-seat public endpoints (`/`, `/static/*`, `/v1/step`, `/v1/match`, `/v1/table/state`, `/v1/skills*`) return `403`, keeping only `/health`, `/healthz`, `/v1/admin/config`, and the bearer-protected Seat Robot API routes active.

## TDD Plan
1. Write `tests/test_seat_api_auth_and_cors.py` covering all 4 requirements above.
2. Run `pytest tests/test_seat_api_auth_and_cors.py` -> confirm RED.
3. Implement HTTP middleware in `src/tenace/server.py`.
4. Run full `pytest -q` (confirm GREEN) + public-repo hygiene check, commit & push `v0.5.4`.
5. Create `tenace-brill-seat-token` in Argolis Secret Manager, build & deploy `tenace:v0.5.4` to `tenace-brill` with `TENACE_SEAT_API_TOKEN` + `TENACE_SEAT_API_ONLY=true`, and live-verify every requirement via `curl`.
