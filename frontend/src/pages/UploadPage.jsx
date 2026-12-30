import React, { useState, useRef } from "react";
import {
  Box,
  Container,
  Typography,
  Card,
  CardContent,
  Button,
  Alert,
  CircularProgress,
  Grid,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableRow,
} from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import ReplayIcon from "@mui/icons-material/Replay";

import { analysisApi } from "../api/analysis";
import { ConfidenceBadge } from "../components/ConfidenceBadge";
import { GradCamViewer } from "../components/GradCamViewer";
import { ScopeDisclaimer } from "../components/ScopeDisclaimer";

export const UploadPage = () => {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [result, setResult] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileSelect = (selectedFile) => {
    setErrorMsg("");
    setResult(null);

    if (!selectedFile) return;

    // Client-side quick validation
    const validTypes = ["image/jpeg", "image/png"];
    if (!validTypes.includes(selectedFile.type)) {
      setErrorMsg("Invalid file type. Only JPEG and PNG images are supported.");
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setErrorMsg("File exceeds the 10 MB limit.");
      return;
    }

    setFile(selectedFile);
    setPreviewUrl(URL.createObjectURL(selectedFile));
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleUploadSubmit = async () => {
    if (!file) return;

    setLoading(true);
    setErrorMsg("");

    try {
      const res = await analysisApi.predict(file);
      setResult(res.data);
    } catch (err) {
      setErrorMsg(err.message || "Failed to analyze image. Please ensure the backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMsg("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <Container maxWidth="lg" sx={{ py: 6 }}>
      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" sx={{ fontWeight: 800 }}>
          Image Forensic Scanner
        </Typography>
        <Typography variant="body2" sx={{ color: "text.secondary" }}>
          Submit genuine or suspected face-swapped facial images for CNN forensic analysis
        </Typography>
      </Box>

      {errorMsg && <Alert severity="error" sx={{ mb: 3 }}>{errorMsg}</Alert>}

      <Grid container spacing={4}>
        {/* Upload Column */}
        <Grid item xs={12} md={result ? 5 : 12}>
          <Card sx={{ p: 3, textAlign: "center" }}>
            <Box
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onClick={() => fileInputRef.current?.click()}
              sx={{
                border: "2px dashed",
                borderColor: previewUrl ? "primary.main" : "rgba(255, 255, 255, 0.15)",
                borderRadius: 2,
                p: 4,
                cursor: "pointer",
                bgcolor: "rgba(0, 229, 255, 0.02)",
                transition: "all 0.2s ease-in-out",
                "&:hover": {
                  borderColor: "primary.main",
                  bgcolor: "rgba(0, 229, 255, 0.05)",
                },
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png"
                style={{ display: "none" }}
                onChange={(e) => handleFileSelect(e.target.files?.[0])}
              />

              {previewUrl ? (
                <Box>
                  <img
                    src={previewUrl}
                    alt="Upload Preview"
                    style={{ maxWidth: "100%", maxHeight: 240, borderRadius: 8, objectFit: "contain" }}
                  />
                  <Typography variant="subtitle2" sx={{ mt: 1, fontWeight: 600 }}>
                    {file?.name}
                  </Typography>
                  <Typography variant="caption" sx={{ color: "text.secondary" }}>
                    {(file?.size / (1024 * 1024)).toFixed(2)} MB • Click to replace image
                  </Typography>
                </Box>
              ) : (
                <Box>
                  <CloudUploadIcon sx={{ fontSize: 48, color: "primary.main", mb: 1.5 }} />
                  <Typography variant="h6" sx={{ fontWeight: 600 }}>
                    Drag & drop image here or click to browse
                  </Typography>
                  <Typography variant="caption" sx={{ color: "text.secondary", display: "block", mt: 0.5 }}>
                    Supports JPEG and PNG formats up to 10 MB
                  </Typography>
                </Box>
              )}
            </Box>

            <Box sx={{ mt: 3, display: "flex", gap: 2, justifyContent: "center" }}>
              <Button
                variant="contained"
                color="primary"
                size="large"
                disabled={!file || loading}
                onClick={handleUploadSubmit}
                startIcon={loading ? <CircularProgress size={20} color="inherit" /> : <CloudUploadIcon />}
              >
                {loading ? "Analyzing Neural Patterns..." : "Run Forensic Scan"}
              </Button>
              {file && (
                <Button variant="outlined" color="inherit" onClick={handleReset} startIcon={<ReplayIcon />}>
                  Reset
                </Button>
              )}
            </Box>
          </Card>

          <ScopeDisclaimer sx={{ mt: 3 }} />
        </Grid>

        {/* Results Column */}
        {result && (
          <Grid item xs={12} md={7}>
            <Card sx={{ p: 3 }}>
              <Typography variant="h6" sx={{ fontWeight: 700, mb: 2 }}>
                Classification Output
              </Typography>

              {/* Confidence Badge */}
              <Box sx={{ mb: 2 }}>
                <ConfidenceBadge prediction={result.prediction} confidence={result.confidence} />
              </Box>

              {/* Reliability / Eligibility Notice */}
              {result.reliability_status && result.reliability_status !== "SUPPORTED" && (
                <Alert
                  severity={result.reliability_status === "UNCERTAIN" ? "warning" : "info"}
                  sx={{ mb: 2 }}
                >
                  <strong>{result.reliability_status.replace(/_/g, " ")}:</strong>{" "}
                  {result.reliability_reason}
                </Alert>
              )}

              {/* Metadata Table */}
              <TableContainer sx={{ mb: 3, bgcolor: "rgba(255,255,255,0.02)", borderRadius: 1 }}>
                <Table size="small">
                  <TableBody>
                    <TableRow>
                      <TableCell sx={{ color: "text.secondary", fontWeight: 600 }}>Original Filename</TableCell>
                      <TableCell>{result.filename_display}</TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell sx={{ color: "text.secondary", fontWeight: 600 }}>Format & Dimensions</TableCell>
                      <TableCell>
                        {result.metadata?.format} ({result.metadata?.dimensions?.[0]} × {result.metadata?.dimensions?.[1]})
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell sx={{ color: "text.secondary", fontWeight: 600 }}>Color Mode</TableCell>
                      <TableCell>{result.metadata?.mode}</TableCell>
                    </TableRow>
                    {result.model_version && (
                      <TableRow>
                        <TableCell sx={{ color: "text.secondary", fontWeight: 600 }}>Model Version</TableCell>
                        <TableCell>
                          {result.model_version}
                          {result.temperature ? ` (temp T=${result.temperature})` : ""}
                        </TableCell>
                      </TableRow>
                    )}
                    {result.reliability_status && (
                      <TableRow>
                        <TableCell sx={{ color: "text.secondary", fontWeight: 600 }}>Reliability Status</TableCell>
                        <TableCell>
                          {result.reliability_status.replace(/_/g, " ")}
                          {typeof result.face_count === "number" ? ` • Faces detected: ${result.face_count}` : ""}
                        </TableCell>
                      </TableRow>
                    )}
                    <TableRow>
                      <TableCell sx={{ color: "text.secondary", fontWeight: 600 }}>Inference Duration</TableCell>
                      <TableCell>{result.processing_time_ms} ms</TableCell>
                    </TableRow>
                  </TableBody>
                </Table>
              </TableContainer>

              {/* Grad-CAM Viewer */}
              <GradCamViewer
                originalSrc={previewUrl}
                gradcamSrc={result.gradcam_path ? analysisApi.getImageUrl(result.gradcam_path) : null}
              />
            </Card>
          </Grid>
        )}
      </Grid>
    </Container>
  );
};
