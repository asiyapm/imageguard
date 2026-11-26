import React, { useState } from "react";
import { Link as RouterLink, useNavigate } from "react-router-dom";
import {
  Box,
  Container,
  Card,
  CardContent,
  Typography,
  TextField,
  Button,
  Alert,
  Link,
  CircularProgress,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
} from "@mui/material";
import PersonAddIcon from "@mui/icons-material/PersonAdd";
import CheckCircleOutlineIcon from "@mui/icons-material/CheckCircleOutline";
import RadioButtonUncheckedIcon from "@mui/icons-material/RadioButtonUnchecked";
import { useAuth } from "../context/AuthContext";

export const RegisterPage = () => {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  // Live password validation checks
  const rules = {
    length: password.length >= 8,
    upper: /[A-Z]/.test(password),
    lower: /[a-z]/.test(password),
    digit: /\d/.test(password),
    special: /[!@#$%^&*(),.?":{}|<>\-_+=\[\]\\\/~`';]/.test(password),
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg("");
    setLoading(true);

    try {
      await register(username, email, password);
      navigate("/dashboard");
    } catch (err) {
      setErrorMsg(err.message || "Registration failed. Please check the inputs.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Container maxWidth="xs" sx={{ minHeight: "80vh", display: "flex", alignItems: "center", py: 6 }}>
      <Card sx={{ width: "100%", p: 2 }}>
        <CardContent>
          <Box sx={{ textAlign: "center", mb: 3 }}>
            <Box
              sx={{
                width: 50,
                height: 50,
                borderRadius: "50%",
                bgcolor: "rgba(0, 229, 255, 0.1)",
                color: "primary.main",
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                mb: 1.5,
              }}
            >
              <PersonAddIcon />
            </Box>
            <Typography variant="h5" sx={{ fontWeight: 700 }}>
              Create Account
            </Typography>
            <Typography variant="body2" sx={{ color: "text.secondary", mt: 0.5 }}>
              Join ImageGuard to analyze and track synthetic media
            </Typography>
          </Box>

          {errorMsg && (
            <Alert severity="error" sx={{ mb: 2 }}>
              {errorMsg}
            </Alert>
          )}

          <Box component="form" onSubmit={handleSubmit} noValidate>
            <TextField
              margin="normal"
              required
              fullWidth
              id="username"
              label="Username"
              name="username"
              autoFocus
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              disabled={loading}
              helperText="3-50 chars, alphanumeric and underscore"
            />
            <TextField
              margin="normal"
              required
              fullWidth
              id="email"
              label="Email Address"
              name="email"
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              disabled={loading}
            />
            <TextField
              margin="normal"
              required
              fullWidth
              name="password"
              label="Password"
              type="password"
              id="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={loading}
            />

            {/* Password Requirement Checklist */}
            <Box sx={{ mt: 1, p: 1.5, bgcolor: "rgba(255,255,255,0.02)", borderRadius: 1 }}>
              <Typography variant="caption" sx={{ color: "text.secondary", fontWeight: 600 }}>
                Security Requirements:
              </Typography>
              <List dense sx={{ py: 0.5 }}>
                {[
                  { text: "At least 8 characters", valid: rules.length },
                  { text: "One uppercase & one lowercase letter", valid: rules.upper && rules.lower },
                  { text: "One numeric digit (0-9)", valid: rules.digit },
                  { text: "One special character (!@#$%...)", valid: rules.special },
                ].map((req, idx) => (
                  <ListItem key={idx} disablePadding sx={{ py: 0.2 }}>
                    <ListItemIcon sx={{ minWidth: 22, color: req.valid ? "success.main" : "text.secondary" }}>
                      {req.valid ? (
                        <CheckCircleOutlineIcon sx={{ fontSize: 16 }} />
                      ) : (
                        <RadioButtonUncheckedIcon sx={{ fontSize: 16 }} />
                      )}
                    </ListItemIcon>
                    <ListItemText
                      primary={req.text}
                      primaryTypographyProps={{
                        variant: "caption",
                        color: req.valid ? "text.primary" : "text.secondary",
                      }}
                    />
                  </ListItem>
                ))}
              </List>
            </Box>

            <Button
              type="submit"
              fullWidth
              variant="contained"
              color="primary"
              size="large"
              disabled={loading}
              sx={{ mt: 3, mb: 2, py: 1.2 }}
            >
              {loading ? <CircularProgress size={24} color="inherit" /> : "Register"}
            </Button>
            <Box sx={{ textAlign: "center", mt: 1 }}>
              <Typography variant="body2" sx={{ color: "text.secondary" }}>
                Already have an account?{" "}
                <Link component={RouterLink} to="/login" color="primary" sx={{ fontWeight: 600 }}>
                  Sign in
                </Link>
              </Typography>
            </Box>
          </Box>
        </CardContent>
      </Card>
    </Container>
  );
};
