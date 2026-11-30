import { defineConfig } from 'astro/config';

// Static site; data dinamis diambil dari FastAPI di browser.
export default defineConfig({
  output: 'static',
  server: {
    host: true,
  },
  vite: {
    server: {
      host: true,
    },
  },
});
