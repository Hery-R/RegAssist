// Tests unitaires (logique pure, environnement Node) ; « @/ » pointe vers src/ comme dans Next.
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  test: { environment: "node" },
});
