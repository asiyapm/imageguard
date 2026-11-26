import React, { createContext, useContext, useState, useEffect } from "react";
import { authApi } from "../api/auth";

const AuthContext = createContext(null);

export const AuthProvider = ({ children }) => {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  // Initialize session and bootstrap CSRF token
  useEffect(() => {
    const initializeAuth = async () => {
      try {
        await authApi.getCsrfToken();
        const res = await authApi.getMe();
        if (res?.data) {
          setUser(res.data);
        }
      } catch (err) {
        setUser(null);
      } finally {
        setLoading(false);
      }
    };

    initializeAuth();
  }, []);

  const login = async (email, password) => {
    await authApi.getCsrfToken();
    const res = await authApi.login({ email, password });
    if (res?.data) {
      setUser(res.data);
    }
    return res;
  };

  const register = async (username, email, password) => {
    await authApi.getCsrfToken();
    const res = await authApi.register({ username, email, password });
    if (res?.data) {
      setUser(res.data);
    }
    return res;
  };

  const logout = async () => {
    try {
      await authApi.logout();
    } finally {
      setUser(null);
    }
  };

  const refreshUser = async () => {
    try {
      const res = await authApi.getMe();
      if (res?.data) {
        setUser(res.data);
      }
    } catch {
      setUser(null);
    }
  };

  const value = {
    user,
    loading,
    isAuthenticated: !!user,
    login,
    register,
    logout,
    refreshUser,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return context;
};
