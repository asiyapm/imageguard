import client from "./client";

export const authApi = {
  // Fetch fresh CSRF token
  getCsrfToken: async () => {
    const res = await client.get("/auth/csrf-token");
    if (res?.data?.csrf_token) {
      sessionStorage.setItem("imageguard_csrf_token", res.data.csrf_token);
    }
    return res.data;
  },

  // Register new account
  register: (payload) => client.post("/auth/register", payload),

  // Authenticate user
  login: (payload) => client.post("/auth/login", payload),

  // Terminate session
  logout: () => {
    sessionStorage.removeItem("imageguard_csrf_token");
    return client.post("/auth/logout");
  },

  // Fetch authenticated user profile
  getMe: () => client.get("/auth/me"),
};
