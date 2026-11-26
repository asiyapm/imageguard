import React from "react";
import { Link as RouterLink, useNavigate } from "react-router-dom";
import {
  AppBar,
  Toolbar,
  Typography,
  Button,
  Box,
  Container,
  IconButton,
  Menu,
  MenuItem,
  Avatar,
  Chip,
} from "@mui/material";
import ShieldIcon from "@mui/icons-material/Security";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import HistoryIcon from "@mui/icons-material/History";
import DashboardIcon from "@mui/icons-material/Dashboard";
import PersonIcon from "@mui/icons-material/Person";
import LogoutIcon from "@mui/icons-material/Logout";
import { useAuth } from "../context/AuthContext";

export const Navbar = () => {
  const { user, isAuthenticated, logout } = useAuth();
  const navigate = useNavigate();
  const [anchorEl, setAnchorEl] = React.useState(null);

  const handleMenuOpen = (event) => setAnchorEl(event.currentTarget);
  const handleMenuClose = () => setAnchorEl(null);

  const handleLogout = async () => {
    handleMenuClose();
    await logout();
    navigate("/");
  };

  return (
    <AppBar position="sticky" sx={{ bgcolor: "background.paper", borderBottom: "1px solid rgba(255,255,255,0.08)" }}>
      <Container maxWidth="xl">
        <Toolbar disableGutters sx={{ justifyContent: "space-between" }}>
          {/* Brand Logo */}
          <Box
            component={RouterLink}
            to="/"
            sx={{
              display: "flex",
              alignItems: "center",
              gap: 1.5,
              textDecoration: "none",
              color: "inherit",
            }}
          >
            <ShieldIcon sx={{ color: "primary.main", fontSize: 30 }} />
            <Box>
              <Typography variant="h6" sx={{ fontWeight: 800, letterSpacing: "-0.02em", color: "#fff", lineHeight: 1 }}>
                IMAGE<span style={{ color: "#00e5ff" }}>GUARD</span>
              </Typography>
              <Typography variant="caption" sx={{ color: "text.secondary", fontSize: 10, letterSpacing: "0.08em" }}>
                AI IMAGE FORENSICS
              </Typography>
            </Box>
          </Box>

          {/* Navigation Links */}
          {isAuthenticated ? (
            <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
              <Button
                component={RouterLink}
                to="/dashboard"
                startIcon={<DashboardIcon />}
                color="inherit"
                sx={{ display: { xs: "none", sm: "flex" } }}
              >
                Dashboard
              </Button>
              <Button
                component={RouterLink}
                to="/upload"
                startIcon={<CloudUploadIcon />}
                variant="contained"
                color="primary"
                sx={{ display: { xs: "none", sm: "flex" } }}
              >
                Scan Image
              </Button>
              <Button
                component={RouterLink}
                to="/history"
                startIcon={<HistoryIcon />}
                color="inherit"
                sx={{ display: { xs: "none", md: "flex" } }}
              >
                History
              </Button>

              {/* User Dropdown */}
              <IconButton onClick={handleMenuOpen} sx={{ p: 0.5, ml: 1 }}>
                <Avatar sx={{ bgcolor: "secondary.main", width: 36, height: 36, fontSize: 14 }}>
                  {user?.username?.[0]?.toUpperCase() || "U"}
                </Avatar>
              </IconButton>
              <Menu
                anchorEl={anchorEl}
                open={Boolean(anchorEl)}
                onClose={handleMenuClose}
                PaperProps={{
                  sx: {
                    bgcolor: "background.paper",
                    border: "1px solid rgba(255,255,255,0.1)",
                    mt: 1.5,
                    minWidth: 180,
                  },
                }}
              >
                <Box sx={{ px: 2, py: 1, borderBottom: "1px solid rgba(255,255,255,0.08)" }}>
                  <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
                    {user?.username}
                  </Typography>
                  <Typography variant="caption" sx={{ color: "text.secondary" }}>
                    {user?.email}
                  </Typography>
                </Box>
                <MenuItem component={RouterLink} to="/dashboard" onClick={handleMenuClose}>
                  <DashboardIcon sx={{ mr: 1.5, fontSize: 20 }} /> Dashboard
                </MenuItem>
                <MenuItem component={RouterLink} to="/upload" onClick={handleMenuClose}>
                  <CloudUploadIcon sx={{ mr: 1.5, fontSize: 20 }} /> Scan Image
                </MenuItem>
                <MenuItem component={RouterLink} to="/history" onClick={handleMenuClose}>
                  <HistoryIcon sx={{ mr: 1.5, fontSize: 20 }} /> History
                </MenuItem>
                <MenuItem component={RouterLink} to="/profile" onClick={handleMenuClose}>
                  <PersonIcon sx={{ mr: 1.5, fontSize: 20 }} /> Profile
                </MenuItem>
                <MenuItem onClick={handleLogout} sx={{ color: "error.main" }}>
                  <LogoutIcon sx={{ mr: 1.5, fontSize: 20 }} /> Sign Out
                </MenuItem>
              </Menu>
            </Box>
          ) : (
            <Box sx={{ display: "flex", gap: 1.5 }}>
              <Button component={RouterLink} to="/login" variant="outlined" color="primary">
                Sign In
              </Button>
              <Button component={RouterLink} to="/register" variant="contained" color="primary">
                Get Started
              </Button>
            </Box>
          )}
        </Toolbar>
      </Container>
    </AppBar>
  );
};
