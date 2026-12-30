import React, { useEffect, useState } from "react";
import { Link as RouterLink } from "react-router-dom";
import {
  Box,
  Container,
  Typography,
  Grid,
  Card,
  CardContent,
  Button,
  CircularProgress,
  Alert,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
} from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import CancelIcon from "@mui/icons-material/Cancel";
import HelpIcon from "@mui/icons-material/Help";
import LayersIcon from "@mui/icons-material/Layers";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from "recharts";

import { dashboardApi } from "../api/dashboard";
import { ConfidenceBadge } from "../components/ConfidenceBadge";
import { ScopeDisclaimer } from "../components/ScopeDisclaimer";

export const DashboardPage = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    const fetchSummary = async () => {
      try {
        const res = await dashboardApi.getSummary();
        setData(res.data);
      } catch (err) {
        setErrorMsg(err.message || "Failed to load dashboard metrics.");
      } finally {
        setLoading(false);
      }
    };
    fetchSummary();
  }, []);

  if (loading) {
    return (
      <Box sx={{ display: "flex", justifyContent: "center", alignItems: "center", minHeight: "70vh" }}>
        <CircularProgress color="primary" />
      </Box>
    );
  }

  const chartData = [
    { name: "No Manipulation Detected", value: data?.real_count || 0, color: "#00e676" },
    { name: "Face-Swap Indicators", value: data?.fake_count || 0, color: "#ff1744" },
    { name: "Inconclusive", value: data?.uncertain_count || 0, color: "#ffab00" },
  ];

  const hasData = (data?.total_analyses || 0) > 0;

  return (
    <Container maxWidth="lg" sx={{ py: 6 }}>
      {/* Header */}
      <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "center", mb: 4, flexWrap: "wrap", gap: 2 }}>
        <Box>
          <Typography variant="h4" sx={{ fontWeight: 800 }}>
            Forensic Workspace Dashboard
          </Typography>
          <Typography variant="body2" sx={{ color: "text.secondary" }}>
            Real-time inspection metrics and classification audit trails
          </Typography>
        </Box>
        <Button
          component={RouterLink}
          to="/upload"
          variant="contained"
          color="primary"
          startIcon={<CloudUploadIcon />}
        >
          New Image Scan
        </Button>
      </Box>

      {errorMsg && <Alert severity="error" sx={{ mb: 3 }}>{errorMsg}</Alert>}

      {/* Scope Notice */}
      <ScopeDisclaimer sx={{ mb: 4 }} />

      {/* Stat Cards */}
      <Grid container spacing={3} sx={{ mb: 4 }}>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ display: "flex", alignItems: "center", gap: 2 }}>
              <LayersIcon sx={{ fontSize: 40, color: "primary.main" }} />
              <Box>
                <Typography variant="h4" sx={{ fontWeight: 700 }}>
                  {data?.total_analyses || 0}
                </Typography>
                <Typography variant="caption" sx={{ color: "text.secondary" }}>
                  Total Scans Performed
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ display: "flex", alignItems: "center", gap: 2 }}>
              <CheckCircleIcon sx={{ fontSize: 40, color: "success.main" }} />
              <Box>
                <Typography variant="h4" sx={{ fontWeight: 700, color: "success.main" }}>
                  {data?.real_count || 0}
                </Typography>
                <Typography variant="caption" sx={{ color: "text.secondary" }}>
                  No Manipulation Detected
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ display: "flex", alignItems: "center", gap: 2 }}>
              <CancelIcon sx={{ fontSize: 40, color: "error.main" }} />
              <Box>
                <Typography variant="h4" sx={{ fontWeight: 700, color: "error.main" }}>
                  {data?.fake_count || 0}
                </Typography>
                <Typography variant="caption" sx={{ color: "text.secondary" }}>
                  Face-Swap Indicators
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ display: "flex", alignItems: "center", gap: 2 }}>
              <HelpIcon sx={{ fontSize: 40, color: "warning.main" }} />
              <Box>
                <Typography variant="h4" sx={{ fontWeight: 700, color: "warning.main" }}>
                  {data?.uncertain_count || 0}
                </Typography>
                <Typography variant="caption" sx={{ color: "text.secondary" }}>
                  Inconclusive
                </Typography>
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Distribution Chart & Recent Activity */}
      <Grid container spacing={3}>
        {/* Recharts Pie Breakdown */}
        <Grid item xs={12} md={5}>
          <Card sx={{ height: "100%", p: 2 }}>
            <Typography variant="subtitle1" sx={{ fontWeight: 700, mb: 1 }}>
              Classification Breakdown
            </Typography>
            <Typography variant="caption" sx={{ color: "text.secondary", display: "block", mb: 2 }}>
              Proportion of genuine vs face-swapped vs uncertain predictions
            </Typography>

            {hasData ? (
              <Box sx={{ width: "100%", height: 260 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={chartData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={80}
                      innerRadius={45}
                      label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                    >
                      {chartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ backgroundColor: "#11192e", border: "1px solid rgba(255,255,255,0.1)" }} />
                  </PieChart>
                </ResponsiveContainer>
              </Box>
            ) : (
              <Box sx={{ textAlign: "center", py: 8 }}>
                <Typography variant="body2" sx={{ color: "text.secondary" }}>
                  No scans recorded yet. Upload an image to populate analytics.
                </Typography>
              </Box>
            )}
          </Card>
        </Grid>

        {/* Recent Scans */}
        <Grid item xs={12} md={7}>
          <Card sx={{ height: "100%", p: 2 }}>
            <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "center", mb: 2 }}>
              <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
                Recent Forensic Audits
              </Typography>
              <Button component={RouterLink} to="/history" size="small" color="primary">
                View All History
              </Button>
            </Box>

            {data?.recent_analyses?.length > 0 ? (
              <TableContainer>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell sx={{ color: "text.secondary" }}>Filename</TableCell>
                      <TableCell sx={{ color: "text.secondary" }}>Verdict</TableCell>
                      <TableCell sx={{ color: "text.secondary" }}>Confidence</TableCell>
                      <TableCell sx={{ color: "text.secondary" }}>Date</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {data.recent_analyses.map((row) => (
                      <TableRow key={row.id}>
                        <TableCell sx={{ fontWeight: 500 }}>{row.filename_display}</TableCell>
                        <TableCell>
                          <ConfidenceBadge prediction={row.prediction} confidence={row.confidence} />
                        </TableCell>
                        <TableCell sx={{ fontWeight: 600 }}>{Math.round(row.confidence * 100)}%</TableCell>
                        <TableCell sx={{ color: "text.secondary", fontSize: 12 }}>
                          {row.created_at ? new Date(row.created_at).toLocaleDateString() : "—"}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            ) : (
              <Box sx={{ textAlign: "center", py: 8 }}>
                <Typography variant="body2" sx={{ color: "text.secondary" }}>
                  No recent scans available.
                </Typography>
              </Box>
            )}
          </Card>
        </Grid>
      </Grid>
    </Container>
  );
};
