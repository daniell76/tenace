# Conductor Plan: Compass-Positioned West/East Dummy Hands (`v0.7.3`)

## Problem
On `/mobile`, when East or West was Dummy, the Dummy cards were displayed inside `#north-zone` at the top of the screen, which made it visually confusing whether North or East/West held those cards.

## Design (Xinrui-Style True Compass Dummy Placement)
Inspired by Xinrui Bridge's horizontal compact dummy card tiles (`dcards` 82×60 aspect ratio):
- **North is Dummy (South declares):** Top (`#north-zone`) shows North's interactive jumbo Dummy card fan (2-tap play).
- **West is Dummy (East declares):**
  - Top (`#north-zone`) shows ONLY North's normal compact pill (`N · Partner`).
  - Left (`#west-seat-box`) expands cleanly (`~70px`) to show `#west-dummy-col`: `W · Dummy` + HCP + vertical suit-grouped stack of crisp Xinrui-style ivory card tiles (`♠ A`, `♠ 2`, `♥ K`, ...).
  - Right (`#east-seat-box`) shows a compact `Decl` badge under `E`.
- **East is Dummy (West declares):**
  - Top (`#north-zone`) shows ONLY North's normal compact pill (`N · Partner`).
  - Right (`#east-seat-box`) expands cleanly (`~70px`) to show `#east-dummy-col`: `E · Dummy` + HCP + vertical suit-grouped stack of crisp Xinrui-style ivory card tiles.
  - Left (`#west-seat-box`) shows a compact `Decl` badge under `W`.
- **South is Dummy (North declares):** Bottom (`#south-zone`) shows South's cards labeled `Dummy (North Playing)`; Top shows `N · Declarer`.
- **Center 4-Compass Trick Square:** Scales smoothly (`width: min(236px, 100%)`) between the side zones so 375px+ iPhones have zero clipping or overlap.

## Verification
- TDD test in `tests/test_mobile_pwa.py` asserting `#west-dummy-col` and `#east-dummy-col` exist and `#side-dummy-strip` is removed from `#north-zone`.
- `node --check src/tenace/web/mobile.js`, `pytest`, public-repo hygiene check, deploy `v0.7.3` to `tenace-play`, and live HTTP verification (keeping `tenace-brill` untouched).
