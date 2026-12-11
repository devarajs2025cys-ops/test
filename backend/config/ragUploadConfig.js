import { extname } from 'node:path';
import multer from 'multer';

export const MAX_RAG_FILE_SIZE = 10 * 1024 * 1024;

const ALLOWED_EXTENSION_MIMES = new Map([
  ['.pdf', new Set(['application/pdf'])],
  ['.txt', new Set(['text/plain', 'application/octet-stream'])],
  ['.md', new Set(['text/markdown', 'text/x-markdown', 'text/plain', 'application/octet-stream'])],
  [
    '.markdown',
    new Set(['text/markdown', 'text/x-markdown', 'text/plain', 'application/octet-stream']),
  ],
  [
    '.csv',
    new Set(['text/csv', 'application/csv', 'application/vnd.ms-excel', 'text/plain']),
  ],
  [
    '.docx',
    new Set([
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      'application/zip',
      'application/octet-stream',
    ]),
  ],
  ['.jpg', new Set(['image/jpeg'])],
  ['.jpeg', new Set(['image/jpeg'])],
  ['.png', new Set(['image/png'])],
]);

export function resolveRagMimeType(originalName = '', rawMimeType = '') {
  const extension = extname(originalName).toLowerCase();
  const normalizedMime = String(rawMimeType || '')
    .split(';')[0]
    .trim()
    .toLowerCase();

  if (normalizedMime) return normalizedMime;
  if (extension === '.pdf') return 'application/pdf';
  if (extension === '.txt') return 'text/plain';
  if (extension === '.md' || extension === '.markdown') return 'text/markdown';
  if (extension === '.csv') return 'text/csv';
  if (extension === '.docx') {
    return 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
  }
  if (extension === '.jpg' || extension === '.jpeg') return 'image/jpeg';
  if (extension === '.png') return 'image/png';
  return 'application/octet-stream';
}

export const ragUpload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_RAG_FILE_SIZE,
    files: 1,
  },
  fileFilter: (req, file, callback) => {
    req.uploadMaxSizeMb = 10;
    const extension = extname(file.originalname || '').toLowerCase();
    const allowedMimes = ALLOWED_EXTENSION_MIMES.get(extension);
    const normalizedMime = String(file.mimetype || '')
      .split(';')[0]
      .trim()
      .toLowerCase();

    if (!allowedMimes || (normalizedMime && !allowedMimes.has(normalizedMime))) {
      const error = new Error(
        'Only PDF, TXT, MD, CSV, DOCX, JPG, JPEG, and PNG files up to 10 MB are allowed.'
      );
      error.statusCode = 400;
      return callback(error);
    }

    return callback(null, true);
  },
});
