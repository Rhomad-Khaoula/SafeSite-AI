/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: "#10233f",
        brand: "#2878c8",
        canvas: "#f4f7fb",
      },
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui"] },
      boxShadow: { card: "0 8px 24px rgba(16, 35, 63, .06)" },
    },
  },
  plugins: [],
};
