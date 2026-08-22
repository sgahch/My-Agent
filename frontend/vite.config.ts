import { fileURLToPath, URL } from 'node:url'

import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// The backend has no CORS middleware, so in dev we proxy same-origin requests
// to the FastAPI server. This keeps auth (Bearer header) and SSE streaming free
// of preflight/CORS issues. For a production build set VITE_API_BASE_URL to the
// real backend origin and configure CORS or a reverse proxy there.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const proxyTarget = env.VITE_PROXY_TARGET || 'http://localhost:8000'

  return {
    plugins: [react()],
    resolve: {
      alias: {
        '@': fileURLToPath(new URL('./src', import.meta.url)),
      },
    },
    server: {
      port: 5173,
      proxy: {
        '/v1': { target: proxyTarget, changeOrigin: true },
        '/auth': { target: proxyTarget, changeOrigin: true },
        // Backend health check lives at the root ("/"). Map /health -> / here.
        '/health': {
          target: proxyTarget,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/health/, '/'),
        },
      },
    },
  }
})
