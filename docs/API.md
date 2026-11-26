# ImageGuard — API Specification

> Base URL: `/api`  
> All responses are JSON: `{ "status": "success"|"error", "data": {...}, "message": "..." }`  
> Authentication: HTTP-only SameSite session cookies.  
> CSRF: Required on all state-changing requests (POST/PUT/DELETE) via `X-CSRFToken` header.

---

## Authentication — `/api/auth`

### POST `/api/auth/register`
Create a new user account.

**Request Body:**
```json
{
  "username": "string (3-50 chars, alphanumeric + underscore)",
  "email": "string (valid email, unique)",
  "password": "string (min 8 chars, 1 upper, 1 lower, 1 digit, 1 special)"
}
```

**Success (201):**
```json
{
  "status": "success",
  "data": { "id": 1, "username": "alice", "email": "alice@example.com" },
  "message": "Registration successful."
}
```

**Errors:** 400 (validation), 409 (email already exists)

---

### POST `/api/auth/login`
Authenticate and create a session.

**Request Body:**
```json
{
  "email": "string",
  "password": "string"
}
```

**Success (200):**
```json
{
  "status": "success",
  "data": { "id": 1, "username": "alice", "email": "alice@example.com" },
  "message": "Login successful."
}
```

**Errors:** 401 (invalid credentials)

---

### POST `/api/auth/logout`
End the current session.

**Success (200):**
```json
{
  "status": "success",
  "data": null,
  "message": "Logged out successfully."
}
```

---

### GET `/api/auth/me`
Get the currently authenticated user.

**Success (200):**
```json
{
  "status": "success",
  "data": { "id": 1, "username": "alice", "email": "alice@example.com" },
  "message": null
}
```

**Errors:** 401 (not authenticated)

---

## Analysis — `/api/analysis`

### POST `/api/analysis/predict`
Upload an image for REAL/FAKE/UNCERTAIN prediction.

**Request:** `multipart/form-data` with field `image` (JPEG/PNG, max 10 MB).

**Success (200):**
```json
{
  "status": "success",
  "data": {
    "id": 42,
    "prediction": "FAKE",
    "confidence": 0.934,
    "metadata": {
      "format": "JPEG",
      "dimensions": [1024, 768],
      "file_size_bytes": 245760,
      "mode": "RGB",
      "has_exif": true
    },
    "created_at": "2026-11-26T10:30:00Z",
    "filename_display": "photo.jpg"
  },
  "message": "Analysis complete. This is an estimate, not proof of authenticity."
}
```

**Errors:** 400 (no file / invalid type / too large), 401, 503 (model not loaded)

---

### GET `/api/analysis/history`
List the current user's analysis history (paginated).

**Query Params:** `page` (default 1), `per_page` (default 20, max 100)

**Success (200):**
```json
{
  "status": "success",
  "data": {
    "items": [
      {
        "id": 42,
        "prediction": "FAKE",
        "confidence": 0.934,
        "filename_display": "photo.jpg",
        "created_at": "2026-11-26T10:30:00Z"
      }
    ],
    "page": 1,
    "per_page": 20,
    "total": 1,
    "pages": 1
  },
  "message": null
}
```

---

### GET `/api/analysis/history/<id>`
Get a single analysis record (owner only).

**Success (200):**
```json
{
  "status": "success",
  "data": {
    "id": 42,
    "prediction": "FAKE",
    "confidence": 0.934,
    "metadata": { "format": "JPEG", "dimensions": [1024, 768], "file_size_bytes": 245760, "mode": "RGB", "has_exif": true },
    "filename_display": "photo.jpg",
    "created_at": "2026-11-26T10:30:00Z"
  },
  "message": null
}
```

**Errors:** 401, 403 (not owner), 404

---

### DELETE `/api/analysis/history/<id>`
Delete a single analysis record (owner only).

**Success (200):**
```json
{
  "status": "success",
  "data": null,
  "message": "Analysis record deleted."
}
```

**Errors:** 401, 403, 404

---

## Dashboard — `/api/dashboard`

### GET `/api/dashboard/summary`
Aggregated stats for the current user.

**Success (200):**
```json
{
  "status": "success",
  "data": {
    "total_analyses": 15,
    "real_count": 5,
    "fake_count": 8,
    "uncertain_count": 2,
    "recent_analyses": [
      {
        "id": 42,
        "prediction": "FAKE",
        "confidence": 0.934,
        "filename_display": "photo.jpg",
        "created_at": "2026-11-26T10:30:00Z"
      }
    ]
  },
  "message": null
}
```

---

## Profile — `/api/profile`

### GET `/api/profile`
Get current user's profile.

### PUT `/api/profile`
Update username (not email or password in v1).

**Request Body:**
```json
{ "username": "new_username" }
```

---

## Common Error Format

```json
{
  "status": "error",
  "data": null,
  "message": "Human-readable error message."
}
```

## HTTP Status Codes Used
| Code | Meaning                     |
|------|-----------------------------|
| 200  | Success                     |
| 201  | Created (register)          |
| 400  | Bad request / validation    |
| 401  | Not authenticated           |
| 403  | Forbidden (not owner)       |
| 404  | Not found                   |
| 409  | Conflict (duplicate email)  |
| 413  | File too large              |
| 429  | Rate limited                |
| 500  | Internal server error       |
| 503  | Model not available         |
