import React, { useEffect, useState } from "react";
import {
  Box,
  Container,
  Typography,
  Card,
  CardContent,
  TextField,
  Button,
  Alert,
  CircularProgress,
  Grid,
} from "@mui/material";
import PersonIcon from "@mui/icons-material/Person";
import SaveIcon from "@mui/icons-material/Save";
import { dashboardApi } from "../api/dashboard";
import { useAuth } from "../context/AuthContext";

export const ProfilePage = () => {
  const { user, refreshUser } = useAuth();
  const [profileData, setProfileData] = useState(null);
  const [username, setUsername] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [successMsg, setSuccessMsg] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    const fetchProfile = async () => {
      try {
        const res = await dashboardApi.getProfile();
        setProfileData(res.data);
        setUsername(res.data.username);
      } catch (err) {
        setErrorMsg(err.message || "Failed to load profile.");
      } finally {
        setLoading(false);
      }
    };
    fetchProfile();
  }, []);

  const handleUpdateUsername = async (e) => {
    e.preventDefault();
    setSaving(true);
    setSuccessMsg("");
    setErrorMsg("");

    try {
      await dashboardApi.updateProfile({ username });
      setSuccessMsg("Username updated successfully.");
      await refreshUser();
    } catch (err) {
      setErrorMsg(err.message || "Failed to update profile.");
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <Box sx={{ display: "flex", justifyContent: "center", alignItems: "center", minHeight: "70vh" }}>
        <CircularProgress color="primary" />
      </Box>
    );
  }

  return (
    <Container maxWidth="sm" sx={{ py: 6 }}>
      <Box sx={{ mb: 4, textAlign: "center" }}>
        <Box
          sx={{
            width: 64,
            height: 64,
            borderRadius: "50%",
            bgcolor: "rgba(0, 229, 255, 0.1)",
            color: "primary.main",
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            mb: 2,
          }}
        >
          <PersonIcon sx={{ fontSize: 36 }} />
        </Box>
        <Typography variant="h4" sx={{ fontWeight: 800 }}>
          User Profile
        </Typography>
        <Typography variant="body2" sx={{ color: "text.secondary" }}>
          Manage your account credentials and system preferences
        </Typography>
      </Box>

      {successMsg && <Alert severity="success" sx={{ mb: 3 }}>{successMsg}</Alert>}
      {errorMsg && <Alert severity="error" sx={{ mb: 3 }}>{errorMsg}</Alert>}

      <Card sx={{ p: 2 }}>
        <CardContent>
          <Grid container spacing={2} sx={{ mb: 3 }}>
            <Grid item xs={6}>
              <Typography variant="caption" sx={{ color: "text.secondary" }}>
                Account Email
              </Typography>
              <Typography variant="body1" sx={{ fontWeight: 600 }}>
                {profileData?.email}
              </Typography>
            </Grid>
            <Grid item xs={6}>
              <Typography variant="caption" sx={{ color: "text.secondary" }}>
                Total Scans Executed
              </Typography>
              <Typography variant="body1" sx={{ fontWeight: 600, color: "primary.main" }}>
                {profileData?.total_scans || 0}
              </Typography>
            </Grid>
          </Grid>

          <Box component="form" onSubmit={handleUpdateUsername}>
            <TextField
              fullWidth
              label="Username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              disabled={saving}
              helperText="Alphanumeric, between 3 and 50 characters"
              margin="normal"
            />
            <Button
              type="submit"
              variant="contained"
              color="primary"
              disabled={saving || username === profileData?.username}
              startIcon={saving ? <CircularProgress size={20} color="inherit" /> : <SaveIcon />}
              sx={{ mt: 2 }}
            >
              Save Profile Changes
            </Button>
          </Box>
        </CardContent>
      </Card>
    </Container>
  );
};
