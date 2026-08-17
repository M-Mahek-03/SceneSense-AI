/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg:      "#03060f",
        panel:   "#080d1a",
        card:    "#0c1120",
        cyan:    "#00c8ff",
        green:   "#00ff9d",
        amber:   "#ffb800",
        red:     "#ff3b5c",
        purple:  "#a855f7",
        t1:      "#e8f4ff",
        t2:      "#7aa0c0",
        t3:      "#344b63",
      },
      fontFamily: {
        mono: ["JetBrains Mono", "Fira Code", "monospace"],
        sans: ["Inter", "system-ui", "sans-serif"],
      },
      animation: {
        "spin-slow":  "spin 1s linear infinite",
        "blink":      "blink 1.4s ease-in-out infinite",
        "scanline":   "scanline 4s linear infinite",
        "grid-drift": "grid-drift 12s linear infinite",
        "fade-up":    "fadeSlideUp 0.4s ease",
      },
    },
  },
  plugins: [],
};
