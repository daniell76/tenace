/* Tenace Mobile PWA Service Worker — minimal network-first shell cache */
const CACHE_NAME = "tenace-mobile-v0.7.15";
const SHELL_ASSETS = [
  "/mobile",
  "/manifest.webmanifest",
  "/static/mobile.css",
  "/static/mobile.js",
  "/static/icons/tenace-icon.svg",
  "/static/icons/tenace-icon-180.png",
  "/static/icons/tenace-icon-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(SHELL_ASSETS).catch(() => undefined))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key !== CACHE_NAME)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  // Never cache dynamic API or auth endpoints
  if (
    url.pathname.startsWith("/v1/") ||
    url.pathname.startsWith("/seat") ||
    url.pathname === "/health" ||
    url.pathname === "/healthz"
  ) {
    return;
  }

  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.ok && res.type === "basic") {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
        }
        return res;
      })
      .catch(() => caches.match(req))
  );
});
