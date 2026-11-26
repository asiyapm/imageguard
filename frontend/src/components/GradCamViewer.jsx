import React, { useState } from "react";
import {
  Box,
  Typography,
  Card,
  Slider,
  ButtonGroup,
  Button,
  Grid,
} from "@mui/material";
import CompareIcon from "@mui/icons-material/Compare";
import VisibilityIcon from "@mui/icons-material/Visibility";
import LayersIcon from "@mui/icons-material/Layers";

export const GradCamViewer = ({ originalSrc, gradcamSrc }) => {
  const [viewMode, setViewMode] = useState("side_by_side"); // 'side_by_side' | 'overlay'
  const [opacity, setOpacity] = useState(50);

  if (!gradcamSrc) {
    return (
      <Card sx={{ p: 2, textAlign: "center" }}>
        <img
          src={originalSrc}
          alt="Inspected Upload"
          style={{ maxWidth: "100%", maxHeight: 360, borderRadius: 8, objectFit: "contain" }}
        />
        <Typography variant="caption" sx={{ display: "block", mt: 1, color: "text.secondary" }}>
          Original Image Preview
        </Typography>
      </Card>
    );
  }

  return (
    <Card sx={{ p: 2 }}>
      <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "center", mb: 2, flexWrap: "wrap", gap: 1 }}>
        <Box>
          <Typography variant="subtitle2" sx={{ fontWeight: 700, color: "#00e5ff" }}>
            GRAD-CAM EXPLAINABILITY MAP
          </Typography>
          <Typography variant="caption" sx={{ color: "text.secondary" }}>
            Highlights regions that most strongly influenced the neural network prediction.
          </Typography>
        </Box>

        <ButtonGroup size="small" variant="outlined" color="primary">
          <Button
            variant={viewMode === "side_by_side" ? "contained" : "outlined"}
            onClick={() => setViewMode("side_by_side")}
            startIcon={<CompareIcon />}
          >
            Side by Side
          </Button>
          <Button
            variant={viewMode === "overlay" ? "contained" : "outlined"}
            onClick={() => setViewMode("overlay")}
            startIcon={<LayersIcon />}
          >
            Heatmap Overlay
          </Button>
        </ButtonGroup>
      </Box>

      {viewMode === "side_by_side" ? (
        <Grid container spacing={2}>
          <Grid item xs={12} sm={6}>
            <Box sx={{ textAlign: "center", bgcolor: "#070b14", p: 1, borderRadius: 2 }}>
              <img
                src={originalSrc}
                alt="Original"
                style={{ width: "100%", maxHeight: 300, objectFit: "contain", borderRadius: 4 }}
              />
              <Typography variant="caption" sx={{ color: "text.secondary", mt: 1, display: "block" }}>
                Original Upload
              </Typography>
            </Box>
          </Grid>
          <Grid item xs={12} sm={6}>
            <Box sx={{ textAlign: "center", bgcolor: "#070b14", p: 1, borderRadius: 2 }}>
              <img
                src={gradcamSrc}
                alt="Grad-CAM Heatmap"
                style={{ width: "100%", maxHeight: 300, objectFit: "contain", borderRadius: 4 }}
              />
              <Typography variant="caption" sx={{ color: "primary.main", mt: 1, display: "block" }}>
                Feature Activation Heatmap
              </Typography>
            </Box>
          </Grid>
        </Grid>
      ) : (
        <Box sx={{ textAlign: "center" }}>
          <Box
            sx={{
              position: "relative",
              display: "inline-block",
              maxWidth: "100%",
              maxHeight: 380,
              bgcolor: "#070b14",
              p: 1,
              borderRadius: 2,
            }}
          >
            <img
              src={originalSrc}
              alt="Original Base"
              style={{ display: "block", maxWidth: "100%", maxHeight: 340, objectFit: "contain", borderRadius: 4 }}
            />
            <img
              src={gradcamSrc}
              alt="Grad-CAM Overlay"
              style={{
                position: "absolute",
                top: 8,
                left: 8,
                right: 8,
                bottom: 8,
                width: "calc(100% - 16px)",
                height: "calc(100% - 16px)",
                objectFit: "contain",
                opacity: opacity / 100,
                mixBlendMode: "screen",
                borderRadius: 4,
                pointerEvents: "none",
              }}
            />
          </Box>
          <Box sx={{ maxWidth: 300, mx: "auto", mt: 2 }}>
            <Typography variant="caption" sx={{ color: "text.secondary", display: "block", mb: 0.5 }}>
              Heatmap Overlay Opacity: {opacity}%
            </Typography>
            <Slider
              size="small"
              value={opacity}
              onChange={(e, val) => setOpacity(val)}
              color="primary"
            />
          </Box>
        </Box>
      )}
    </Card>
  );
};
