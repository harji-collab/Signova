/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#080B10",
        surface: "#10151D",
        elevated: "#171E29",
        primary: "#438CFF",
        secondary: "#63E6BE",
        ink: "#F4F7FB",
        muted: "#8A97A8",
        danger: "#FF626E",
        warning: "#F6C76A",
      },
      fontFamily: {
        display: ['"Space Grotesk"', "Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
    },
  },
  plugins: [],
};
