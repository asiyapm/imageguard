import React from "react";
import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { ThemeProvider } from "@mui/material";

import { theme } from "../theme";
import { LoginPage } from "../pages/LoginPage";
import { RegisterPage } from "../pages/RegisterPage";
import { NotFoundPage } from "../pages/NotFoundPage";
import { AuthProvider } from "../context/AuthContext";

vi.mock("../api/auth", () => ({
  authApi: {
    getCsrfToken: vi.fn().mockResolvedValue({ data: { csrf_token: "mock-token" } }),
    getMe: vi.fn().mockResolvedValue({ data: null }),
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
  },
}));

const renderWithProviders = (ui, { route = "/" } = {}) => {
  return render(
    <ThemeProvider theme={theme}>
      <MemoryRouter initialEntries={[route]}>
        <AuthProvider>{ui}</AuthProvider>
      </MemoryRouter>
    </ThemeProvider>
  );
};

describe("Authentication and Error Pages", () => {
  it("renders LoginPage with email/username, password fields, and submit button", () => {
    renderWithProviders(<LoginPage />);
    expect(screen.getByLabelText(/Email Address or Username/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Password/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Sign In$/i })).toBeInTheDocument();
  });

  it("renders RegisterPage with username, email, password, and security checklist", () => {
    renderWithProviders(<RegisterPage />);
    expect(screen.getByLabelText(/^Username/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Email Address/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Password/i)).toBeInTheDocument();
    expect(screen.getByText(/Security Requirements:/i)).toBeInTheDocument();
    expect(screen.getByText(/At least 8 characters/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Register$/i })).toBeInTheDocument();
  });

  it("renders NotFoundPage with 404 header and return button", () => {
    renderWithProviders(<NotFoundPage />);
    expect(screen.getByText("404")).toBeInTheDocument();
    expect(screen.getByText(/Page Not Found/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Return to Safety/i })).toBeInTheDocument();
  });
});
