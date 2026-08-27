import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// SPA собирается в web/dist и раздаётся самим FastAPI (L2).
export default defineConfig({
  plugins: [vue()],
  build: { outDir: 'dist', emptyOutDir: true },
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8017' },
  },
})
