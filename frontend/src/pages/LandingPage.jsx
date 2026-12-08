import React from "react";
import { Link as RouterLink } from "react-router-dom";
import {
  Box,
  Container,
  Typography,
  Button,
  Grid,
  Card,
  CardContent,
  Stack,
  Chip,
} from "@mui/material";
import SecurityIcon from "@mui/icons-material/Security";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import VisibilityIcon from "@mui/icons-material/Visibility";
import InsightsIcon from "@mui/icons-material/Insights";
import CodeIcon from "@mui/icons-material/Code";
import SpeedIcon from "@mui/icons-material/Speed";
import { ScopeDisclaimer } from "../components/ScopeDisclaimer";
import { useAuth } from "../context/AuthContext";

export const LandingPage = () => {
  const { isAuthenticated } = useAuth();

  return (
    <Box sx={{ minHeight: "100vh", pb: 10 }}>
      {/* Hero Section */}
      <Box
        sx={{
          py: { xs: 8, md: 12 },
          background: "radial-gradient(ellipse at 50% -20%, rgba(0, 229, 255, 0.15), transparent 70%)",
          borderBottom: "1px solid rgba(255,255,255,0.06)",
        }}
      >
        <Container maxWidth="lg" sx={{ textAlign: "center" }}>
          <Chip
            icon={<SecurityIcon sx={{ fontSize: 16 }} />}
            label="AI-BASED FACE SWAP DETECTION SYSTEM"
            color="primary"
            variant="outlined"
            sx={{ fontWeight: 700, letterSpacing: "0.08em", mb: 3 }}
          />

          <Typography
            variant="h1"
            sx={{
              fontSize: { xs: 36, sm: 48, md: 60 },
              fontWeight: 800,
              maxWidth: 900,
              mx: "auto",
              mb: 3,
              background: "linear-gradient(180deg, #ffffff 30%, #94a3b8 100%)",
              WebkitBackgroundClip: "text",
              WebkitTextFillColor: "transparent",
            }}
          >
            Authenticate Digital Visuals with Forensic Deep Learning
          </Typography>

          <Typography
            variant="h6"
            sx={{
              maxWidth: 750,
              mx: "auto",
              color: "text.secondary",
              fontWeight: 400,
              lineHeight: 1.6,
              mb: 4,
            }}
          >
            ImageGuard inspects facial manipulation artifacts and pixel inconsistencies using fine-tuned MobileNetV2
            transfer learning, delivering calibrated GENUINE PHOTO, FACE-SWAPPED PHOTO, and UNCERTAIN forensic estimates with Grad-CAM explainability.
          </Typography>

          <Stack direction={{ xs: "column", sm: "row" }} spacing={2} justifyContent="center" sx={{ mb: 6 }}>
            <Button
              component={RouterLink}
              to={isAuthenticated ? "/upload" : "/register"}
              variant="contained"
              color="primary"
              size="large"
              startIcon={<CloudUploadIcon />}
              sx={{ px: 4, py: 1.5, fontSize: 16 }}
            >
              Scan Image Now
            </Button>
            <Button
              component={RouterLink}
              to={isAuthenticated ? "/dashboard" : "/login"}
              variant="outlined"
              color="primary"
              size="large"
              sx={{ px: 4, py: 1.5, fontSize: 16 }}
            >
              {isAuthenticated ? "Go to Dashboard" : "Sign In to Account"}
            </Button>
          </Stack>

          {/* Scope Notice */}
          <Box sx={{ maxWidth: 800, mx: "auto" }}>
            <ScopeDisclaimer />
          </Box>
        </Container>
      </Box>

      {/* Feature Grid */}
      <Container maxWidth="lg" sx={{ mt: 10 }}>
        <Box sx={{ textAlign: "center", mb: 8 }}>
          <Typography variant="overline" sx={{ color: "primary.main", fontWeight: 700, letterSpacing: "0.1em" }}>
            FORENSIC ARCHITECTURE
          </Typography>
          <Typography variant="h3" sx={{ fontWeight: 700, mt: 1 }}>
            Engineered for Academic Rigor and Transparency
          </Typography>
        </Box>

        <Grid container spacing={3}>
          <Grid item xs={12} md={4}>
            <Card sx={{ height: "100%", p: 2 }}>
              <CardContent>
                <SpeedIcon sx={{ fontSize: 36, color: "primary.main", mb: 2 }} />
                <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                  MobileNetV2 Backbone
                </Typography>
                <Typography variant="body2" sx={{ color: "text.secondary", lineHeight: 1.6 }}>
                  Pre-trained on ImageNet with 2.2M parameters. Inverted residual blocks with linear bottlenecks extract
                  high-level semantic representations without heavy compute overhead.
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={4}>
            <Card sx={{ height: "100%", p: 2 }}>
              <CardContent>
                <VisibilityIcon sx={{ fontSize: 36, color: "secondary.main", mb: 2 }} />
                <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                  Grad-CAM Visual Heatmaps
                </Typography>
                <Typography variant="body2" sx={{ color: "text.secondary", lineHeight: 1.6 }}>
                  Gradient-weighted Class Activation Mapping computes feature gradients w.r.t the terminal conv layer,
                  pinpointing the spatial facial regions that triggered face-swap detection.
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={4}>
            <Card sx={{ height: "100%", p: 2 }}>
              <CardContent>
                <InsightsIcon sx={{ fontSize: 36, color: "warning.main", mb: 2 }} />
                <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                  Three-Tier Decision Band
                </Typography>
                <Typography variant="body2" sx={{ color: "text.secondary", lineHeight: 1.6 }}>
                  Replaces fragile binary thresholding with an explicit UNCERTAIN band [0.45, 0.55] tuned on validation data,
                  preventing over-confident false alarms on ambiguous visuals.
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      </Container>
    </Box>
  );
};
