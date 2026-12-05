// Réglages de Next.js (générés par create-next-app, gardés tels quels).
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone", // build autonome (server.js) pour l'image Docker
  cacheComponents: true, // mise en cache des composants serveur (défaut de Next.js 16)
  partialPrefetching: true, // préchargement partiel des pages liées
  // Turbopack (le compilateur de Next) passe les .css par Tailwind.
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
