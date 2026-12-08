import React from "react";
import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { ThemeProvider } from "@mui/material";

import { theme } from "../theme";
import { ScopeDisclaimer } from "../components/ScopeDisclaimer";
import { ConfidenceBadge } from "../components/ConfidenceBadge";
import { Navbar } from "../components/Navbar";
import { AuthProvider } from "../context/AuthContext";
import { LandingPage } from "../pages/LandingPage";

// Mock authApi to prevent real network calls in jsdom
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

describe("Frontend Core Components", () => {
  it("renders the mandatory scope and methodology disclaimer accurately", () => {
    renderWithProviders(<ScopeDisclaimer />);
    expect(screen.getByText(/SYSTEM SCOPE & METHODOLOGY NOTICE/i)).toBeInTheDocument();
    expect(
      screen.getByText(/facial manipulation patterns learned from genuine and face-swapped training images/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/analyzes still facial photographs for face-swap tampering/i)
    ).toBeInTheDocument();
  });

  it("renders ConfidenceBadge correctly for REAL, FAKE, and UNCERTAIN classifications", () => {
    const { rerender } = render(
      <ThemeProvider theme={theme}>
        <ConfidenceBadge prediction="REAL" confidence={0.92} />
      </ThemeProvider>
    );
    expect(screen.getByText(/GENUINE PHOTO/i)).toBeInTheDocument();
    expect(screen.getByText(/92%/i)).toBeInTheDocument();

    rerender(
      <ThemeProvider theme={theme}>
        <ConfidenceBadge prediction="FAKE" confidence={0.88} />
      </ThemeProvider>
    );
    expect(screen.getByText(/FACE-SWAPPED PHOTO/i)).toBeInTheDocument();
    expect(screen.getByText(/88%/i)).toBeInTheDocument();

    rerender(
      <ThemeProvider theme={theme}>
        <ConfidenceBadge prediction="UNCERTAIN" confidence={0.50} />
      </ThemeProvider>
    );
    expect(screen.getByText(/UNCERTAIN/i)).toBeInTheDocument();
    expect(screen.getByText(/50%/i)).toBeInTheDocument();
  });

  it("renders Navbar with brand logo and navigation buttons", () => {
    renderWithProviders(<Navbar />);
    const brandElements = screen.getAllByText(/IMAGE/i);
    expect(brandElements.length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/GUARD/i)).toBeInTheDocument();
    expect(screen.getByText(/Sign In/i)).toBeInTheDocument();
    expect(screen.getByText(/Get Started/i)).toBeInTheDocument();
  });

  it("renders LandingPage with hero call to action and architecture highlights", () => {
    renderWithProviders(<LandingPage />);
    expect(
      screen.getByText(/Authenticate Digital Visuals with Forensic Deep Learning/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/MobileNetV2 Backbone/i)).toBeInTheDocument();
    expect(screen.getByText(/Grad-CAM Visual Heatmaps/i)).toBeInTheDocument();
    expect(screen.getByText(/Three-Tier Decision Band/i)).toBeInTheDocument();
  });
});
