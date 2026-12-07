import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: "#E8420F",
        "brand-pressed": "#B8330A",
        navy: "#163A52",
        ink: "#0A0A0A",
        paper: "#FFFFFF",
        grey: { 50: "#F3F3F3", 200: "#D9D9D9", 600: "#6B6B6B" },
      },
      fontFamily: {
        sans: ["Inter", "sans-serif"],
        display: ["Space Grotesk", "sans-serif"],
      },
      fontSize: { xs: "12px", sm: "14px", base: "16px", lg: "20px", xl: "24px", "2xl": "32px", "3xl": "40px" },
      spacing: { 1: "4px", 2: "8px", 3: "12px", 4: "16px", 6: "24px", 8: "32px", 12: "48px", 16: "64px" },
      borderRadius: { none: "0px" },
      boxShadow: { none: "none" },
    },
  },
  plugins: [],
};

export default config;
