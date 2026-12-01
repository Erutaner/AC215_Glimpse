// ESLint flat config for the static frontend (src/frontend-app/public/js).
// The app is plain browser ES modules with no build step, so these rules
// catch real bugs rather than style.
export default [
  {
    languageOptions: {
      ecmaVersion: 2023,
      sourceType: "module",
    },
    rules: {
      "no-dupe-keys": "error",
      "no-duplicate-case": "error",
      "no-unreachable": "error",
      "no-const-assign": "error",
      "no-func-assign": "error",
      "no-import-assign": "error",
      "no-self-assign": "error",
      "no-unsafe-finally": "error",
      "use-isnan": "error",
      "valid-typeof": "error",
      "no-unused-vars": "warn",
    },
  },
];
