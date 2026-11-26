import client from "./client";

export const analysisApi = {
  // Submit image for AI synthetic vs real analysis
  predict: (file) => {
    const formData = new FormData();
    formData.append("image", file);
    return client.post("/analysis/predict", formData, {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    });
  },

  // Fetch paginated analysis history
  getHistory: (page = 1, perPage = 20) =>
    client.get(`/analysis/history?page=${page}&per_page=${perPage}`),

  // Get specific analysis record detail
  getHistoryDetail: (id) => client.get(`/analysis/history/${id}`),

  // Delete analysis record and associated images
  deleteHistoryRecord: (id) => client.delete(`/analysis/history/${id}`),

  // URL helper for serving uploaded or gradcam images
  getImageUrl: (filename) => `/api/analysis/image/${filename}`,
};
