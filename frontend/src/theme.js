import { createTheme } from "@mui/material/styles";

export const theme = createTheme({
  palette: {
    mode: "dark",
    primary: {
      main: "#00e5ff", // Cyber cyan
      light: "#6effff",
      dark: "#00b2cc",
      contrastText: "#000000",
    },
    secondary: {
      main: "#7c4dff", // Deep violet accent
      light: "#b47cff",
      dark: "#3f1dcb",
    },
    background: {
      default: "#0a0f1d", // Deep navy space
      paper: "#11192e",   // Card slate
    },
    success: {
      main: "#00e676", // Authentic / Real
      contrastText: "#000000",
    },
    error: {
      main: "#ff1744", // Synthetic / Fake
      contrastText: "#ffffff",
    },
    warning: {
      main: "#ffab00", // Uncertain / Indeterminate
      contrastText: "#000000",
    },
    text: {
      primary: "#f1f5f9",
      secondary: "#94a3b8",
    },
    divider: "rgba(255, 255, 255, 0.08)",
  },
  typography: {
    fontFamily: "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
    h1: { fontWeight: 700, letterSpacing: "-0.02em" },
    h2: { fontWeight: 700, letterSpacing: "-0.02em" },
    h3: { fontWeight: 600, letterSpacing: "-0.01em" },
    h4: { fontWeight: 600, letterSpacing: "-0.01em" },
    h5: { fontWeight: 600 },
    h6: { fontWeight: 600 },
    button: { textTransform: "none", fontWeight: 600 },
  },
  shape: {
    borderRadius: 8,
  },
  components: {
    MuiButton: {
      styleOverrides: {
        root: {
          borderRadius: 8,
          padding: "8px 20px",
          transition: "all 0.2s ease-in-out",
        },
        containedPrimary: {
          boxShadow: "0 0 15px rgba(0, 229, 255, 0.25)",
          "&:hover": {
            boxShadow: "0 0 25px rgba(0, 229, 255, 0.45)",
          },
        },
      },
    },
    MuiCard: {
      styleOverrides: {
        root: {
          backgroundImage: "none",
          border: "1px solid rgba(255, 255, 255, 0.08)",
          boxShadow: "0 4px 20px rgba(0, 0, 0, 0.4)",
        },
      },
    },
    MuiPaper: {
      styleOverrides: {
        root: {
          backgroundImage: "none",
        },
      },
    },
  },
});
