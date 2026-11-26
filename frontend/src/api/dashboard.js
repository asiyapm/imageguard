import client from "./client";

export const dashboardApi = {
  // Aggregate stats (counts, recent scans)
  getSummary: () => client.get("/dashboard/summary"),

  // User profile
  getProfile: () => client.get("/profile"),

  // Update profile
  updateProfile: (payload) => client.put("/profile", payload),
};
