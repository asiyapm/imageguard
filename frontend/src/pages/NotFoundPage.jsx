import React from "react";
import { Link as RouterLink } from "react-router-dom";
import { Box, Container, Typography, Button } from "@mui/material";
import ErrorOutlineIcon from "@mui/icons-material/ErrorOutline";

export const NotFoundPage = () => {
  return (
    <Container maxWidth="sm" sx={{ py: 12, textAlign: "center" }}>
      <ErrorOutlineIcon sx={{ fontSize: 72, color: "primary.main", mb: 2 }} />
      <Typography variant="h2" sx={{ fontWeight: 800, mb: 1 }}>
        404
      </Typography>
      <Typography variant="h5" sx={{ fontWeight: 600, mb: 2 }}>
        Page Not Found
      </Typography>
      <Typography variant="body1" sx={{ color: "text.secondary", mb: 4 }}>
        The forensic resource or route you requested does not exist or has been relocated.
      </Typography>
      <Button component={RouterLink} to="/" variant="contained" color="primary">
        Return to Safety
      </Button>
    </Container>
  );
};
