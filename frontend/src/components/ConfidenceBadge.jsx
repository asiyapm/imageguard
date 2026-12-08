import React from "react";
import { Box, Chip, Typography, LinearProgress } from "@mui/material";
import CheckCircleOutlineIcon from "@mui/icons-material/CheckCircleOutline";
import CancelOutlinedIcon from "@mui/icons-material/CancelOutlined";
import HelpOutlineIcon from "@mui/icons-material/HelpOutline";

export const ConfidenceBadge = ({ prediction, confidence }) => {
  const isReal = prediction === "REAL" || prediction === "GENUINE PHOTO";
  const isFake = prediction === "FAKE" || prediction === "FACE-SWAPPED PHOTO";
  const isUncertain = prediction === "UNCERTAIN";

  const color = isReal ? "success" : isFake ? "error" : "warning";
  const label = isReal ? "GENUINE PHOTO" : isFake ? "FACE-SWAPPED PHOTO" : "UNCERTAIN";
  const icon = isReal ? (
    <CheckCircleOutlineIcon />
  ) : isFake ? (
    <CancelOutlinedIcon />
  ) : (
    <HelpOutlineIcon />
  );

  const percentage = Math.round((confidence || 0) * 100);

  return (
    <Box sx={{ display: "inline-flex", flexDirection: "column", gap: 1 }}>
      <Chip
        icon={icon}
        label={label}
        color={color}
        variant="filled"
        sx={{
          fontWeight: 700,
          fontSize: 13,
          letterSpacing: "0.05em",
          px: 1,
          py: 2.2,
          boxShadow: isFake
            ? "0 0 15px rgba(255, 23, 68, 0.4)"
            : isReal
            ? "0 0 15px rgba(0, 230, 118, 0.4)"
            : "0 0 15px rgba(255, 171, 0, 0.4)",
        }}
      />
      <Box sx={{ width: "100%" }}>
        <Box sx={{ display: "flex", justifyContent: "space-between", mb: 0.5 }}>
          <Typography variant="caption" sx={{ color: "text.secondary" }}>
            Confidence
          </Typography>
          <Typography variant="caption" sx={{ fontWeight: 700, color: `${color}.main` }}>
            {percentage}%
          </Typography>
        </Box>
        <LinearProgress
          variant="determinate"
          value={percentage}
          color={color}
          sx={{ height: 6, borderRadius: 3, bgcolor: "rgba(255,255,255,0.08)" }}
        />
      </Box>
    </Box>
  );
};
