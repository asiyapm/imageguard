import React from "react";
import { Alert, AlertTitle, Box, Typography } from "@mui/material";
import InfoOutlinedIcon from "@mui/icons-material/InfoOutlined";

export const ScopeDisclaimer = ({ sx = {} }) => {
  return (
    <Alert
      severity="info"
      icon={<InfoOutlinedIcon sx={{ color: "#00e5ff" }} />}
      sx={{
        bgcolor: "rgba(0, 229, 255, 0.05)",
        border: "1px solid rgba(0, 229, 255, 0.2)",
        color: "#f1f5f9",
        borderRadius: 2,
        ...sx,
      }}
    >
      <AlertTitle sx={{ fontWeight: 700, color: "#00e5ff", fontSize: 13, letterSpacing: "0.05em" }}>
        SYSTEM SCOPE & METHODOLOGY NOTICE
      </AlertTitle>
      <Typography variant="body2" sx={{ color: "text.secondary", fontSize: 13, lineHeight: 1.5 }}>
        This model estimates face-swap patterns learned from training data. It is NOT definitive proof of authenticity:
        &ldquo;NO SUPPORTED MANIPULATION DETECTED&rdquo; does not confirm an image is genuine. Fully AI-generated image
        detection and general photo tampering (splicing, copy-move, inpainting) are currently unsupported (Future Work).
      </Typography>
    </Alert>
  );
};
