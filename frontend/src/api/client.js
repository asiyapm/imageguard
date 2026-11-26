import axios from "axios";

// Standard Axios instance configured for HTTP-only SameSite session authentication
const client = axios.create({
  baseURL: "/api",
  withCredentials: true,
  headers: {
    "Content-Type": "application/json",
  },
});

// Request interceptor to automatically attach CSRF token if available
client.interceptors.request.use(
  (config) => {
    const csrfToken = sessionStorage.getItem("imageguard_csrf_token");
    if (csrfToken && ["post", "put", "delete", "patch"].includes(config.method?.toLowerCase())) {
      config.headers["X-CSRFToken"] = csrfToken;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor for centralized error unwrapping
client.interceptors.response.use(
  (response) => response.data,
  (error) => {
    const errorResponse = error.response?.data || {
      status: "error",
      message: error.message || "A network or server error occurred.",
    };
    return Promise.reject(errorResponse);
  }
);

export default client;
