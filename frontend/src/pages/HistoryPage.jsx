import React, { useEffect, useState } from "react";
import {
  Box,
  Container,
  Typography,
  Card,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Pagination,
  IconButton,
  CircularProgress,
  Alert,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Button,
} from "@mui/material";
import DeleteOutlineIcon from "@mui/icons-material/DeleteOutline";
import VisibilityIcon from "@mui/icons-material/Visibility";

import { analysisApi } from "../api/analysis";
import { ConfidenceBadge } from "../components/ConfidenceBadge";
import { GradCamViewer } from "../components/GradCamViewer";

export const HistoryPage = () => {
  const [items, setItems] = useState([]);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState("");

  // Detail Modal State
  const [selectedRecord, setSelectedRecord] = useState(null);
  const [modalLoading, setModalLoading] = useState(false);

  const fetchHistory = async (pageNum = 1) => {
    setLoading(true);
    setErrorMsg("");
    try {
      const res = await analysisApi.getHistory(pageNum, 10);
      setItems(res.data.items);
      setPage(res.data.page);
      setTotalPages(res.data.pages);
    } catch (err) {
      setErrorMsg(err.message || "Failed to load analysis history.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory(page);
  }, [page]);

  const handleOpenDetail = async (id) => {
    setModalLoading(true);
    try {
      const res = await analysisApi.getHistoryDetail(id);
      setSelectedRecord(res.data);
    } catch (err) {
      setErrorMsg(err.message || "Failed to load record details.");
    } finally {
      setModalLoading(false);
    }
  };

  const handleDelete = async (id) => {
    if (!window.confirm("Are you sure you want to delete this analysis record and stored image?")) {
      return;
    }
    try {
      await analysisApi.deleteHistoryRecord(id);
      fetchHistory(page);
    } catch (err) {
      setErrorMsg(err.message || "Failed to delete record.");
    }
  };

  return (
    <Container maxWidth="lg" sx={{ py: 6 }}>
      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" sx={{ fontWeight: 800 }}>
          Forensic Scan History
        </Typography>
        <Typography variant="body2" sx={{ color: "text.secondary" }}>
          Audit trail of past predictions, confidence scores, and visual explainability maps
        </Typography>
      </Box>

      {errorMsg && <Alert severity="error" sx={{ mb: 3 }}>{errorMsg}</Alert>}

      <Card>
        {loading ? (
          <Box sx={{ display: "flex", justifyContent: "center", py: 8 }}>
            <CircularProgress color="primary" />
          </Box>
        ) : items.length > 0 ? (
          <>
            <TableContainer>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell sx={{ color: "text.secondary" }}>ID</TableCell>
                    <TableCell sx={{ color: "text.secondary" }}>Filename</TableCell>
                    <TableCell sx={{ color: "text.secondary" }}>Classification</TableCell>
                    <TableCell sx={{ color: "text.secondary" }}>Confidence</TableCell>
                    <TableCell sx={{ color: "text.secondary" }}>Date</TableCell>
                    <TableCell align="right" sx={{ color: "text.secondary" }}>Actions</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {items.map((row) => (
                    <TableRow key={row.id}>
                      <TableCell sx={{ color: "text.secondary" }}>#{row.id}</TableCell>
                      <TableCell sx={{ fontWeight: 600 }}>{row.filename_display}</TableCell>
                      <TableCell>
                        <ConfidenceBadge prediction={row.prediction} confidence={row.confidence} />
                      </TableCell>
                      <TableCell sx={{ fontWeight: 600 }}>{Math.round(row.confidence * 100)}%</TableCell>
                      <TableCell sx={{ color: "text.secondary", fontSize: 13 }}>
                        {row.created_at ? new Date(row.created_at).toLocaleString() : "—"}
                      </TableCell>
                      <TableCell align="right">
                        <IconButton
                          color="primary"
                          size="small"
                          onClick={() => handleOpenDetail(row.id)}
                          title="View Details"
                        >
                          <VisibilityIcon />
                        </IconButton>
                        <IconButton
                          color="error"
                          size="small"
                          onClick={() => handleDelete(row.id)}
                          title="Delete Record"
                        >
                          <DeleteOutlineIcon />
                        </IconButton>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>

            {totalPages > 1 && (
              <Box sx={{ display: "flex", justifyContent: "center", p: 3 }}>
                <Pagination
                  count={totalPages}
                  page={page}
                  onChange={(e, val) => setPage(val)}
                  color="primary"
                />
              </Box>
            )}
          </>
        ) : (
          <Box sx={{ textAlign: "center", py: 8 }}>
            <Typography variant="body2" sx={{ color: "text.secondary" }}>
              No history found. You have not submitted any images for analysis yet.
            </Typography>
          </Box>
        )}
      </Card>

      {/* Record Detail Modal */}
      <Dialog
        open={Boolean(selectedRecord)}
        onClose={() => setSelectedRecord(null)}
        maxWidth="md"
        fullWidth
        PaperProps={{ sx: { bgcolor: "background.paper", border: "1px solid rgba(255,255,255,0.1)" } }}
      >
        <DialogTitle sx={{ fontWeight: 700 }}>
          Forensic Scan Audit #{selectedRecord?.id}
        </DialogTitle>
        <DialogContent dividers>
          {selectedRecord && (
            <Box>
              <Box sx={{ mb: 2 }}>
                <ConfidenceBadge
                  prediction={selectedRecord.prediction}
                  confidence={selectedRecord.confidence}
                />
              </Box>
              <Typography variant="body2" sx={{ color: "text.secondary", mb: 2 }}>
                File: {selectedRecord.filename_display} • {selectedRecord.metadata?.format} (
                {selectedRecord.metadata?.dimensions?.[0]} × {selectedRecord.metadata?.dimensions?.[1]}) •{" "}
                {selectedRecord.processing_time_ms} ms
              </Typography>
              <GradCamViewer
                originalSrc={analysisApi.getImageUrl(selectedRecord.filename_stored)}
                gradcamSrc={
                  selectedRecord.gradcam_path
                    ? analysisApi.getImageUrl(selectedRecord.gradcam_path)
                    : null
                }
              />
            </Box>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setSelectedRecord(null)} color="inherit">
            Close
          </Button>
        </DialogActions>
      </Dialog>
    </Container>
  );
};
