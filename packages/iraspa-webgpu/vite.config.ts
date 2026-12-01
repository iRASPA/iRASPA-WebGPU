import { defineConfig } from "vite";
import { resolve } from "node:path";
import dts from "vite-plugin-dts";

export default defineConfig({
  plugins: [
    dts({
      include: ["src"],
      rollupTypes: true,
    }),
  ],
  build: {
    lib: {
      entry: resolve(__dirname, "src/index.ts"),
      name: "iRASPA",
      formats: ["es", "iife"],
      fileName: (format) => {
        if (format === "es") return "iraspa-webgpu.js";
        return "iraspa-webgpu.iife.js";
      },
    },
    sourcemap: true,
    minify: "esbuild",
    rollupOptions: {
      output: {
        // Ensure IIFE assigns window.iRASPA = exports
        extend: true,
      },
    },
  },
});
