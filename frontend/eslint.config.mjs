// Lint du front (`npm run lint`, aussi lancé par pre-commit).
import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals, // règles React / Next.js, dont les performances (Core Web Vitals)
  ...nextTs, // règles TypeScript (variables inutilisées, any…)
  // Dossiers générés : jamais analysés.
  globalIgnores([".next/**", "out/**", "build/**", "next-env.d.ts"]),
]);

export default eslintConfig;
