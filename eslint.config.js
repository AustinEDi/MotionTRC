// Flat config with no imports, so `npx eslint .` works without installing plugins.
const browserGlobals = {
  window: 'readonly', document: 'readonly', navigator: 'readonly', performance: 'readonly', structuredClone: 'readonly', Option: 'readonly', getComputedStyle: 'readonly',
  URL: 'readonly', Blob: 'readonly', requestAnimationFrame: 'readonly',
  cancelAnimationFrame: 'readonly', setTimeout: 'readonly', clearTimeout: 'readonly',
  console: 'readonly', queueMicrotask: 'readonly', HTMLVideoElement: 'readonly',
  history: 'readonly',
  location: 'readonly',
  TextEncoder: 'readonly',
};

export default [
  {
    files: ['**/*.js'],
    languageOptions: { ecmaVersion: 2023, sourceType: 'module', globals: browserGlobals },
    rules: {
      'no-undef': 'error',
      'no-unused-vars': ['error', { argsIgnorePattern: '^_' }],
      eqeqeq: 'error',
      'prefer-const': 'error',
      'no-var': 'error',
    },
  },
];
