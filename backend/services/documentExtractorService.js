import { extname } from 'node:path';
import { env } from 'node:process';
import mammoth from 'mammoth';
import { extractText } from 'unpdf';
import { resolveRagMimeType } from '../config/ragUploadConfig.js';

const MAX_EXTRACTED_CHARS = 150_000;
const MIN_PDF_TEXT_CHARS = 20;

export function normalizeExtractedText(raw = '') {
  return String(raw)
    .replace(/^\uFEFF/, '')
    .replace(/\u0000/g, '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

async function extractWithGeminiMultimodal({ aiClient, buffer, mimeType, originalName, model }) {
  if (!aiClient) {
    const err = new Error(
      'Gemini is not configured to analyze images or scanned PDFs. Set GEMINI_API_KEY on the backend.'
    );
    err.statusCode = 503;
    throw err;
  }

  const prompt = [
    `Extract all readable text, headings, tables, metrics, status values, and key visual details from this file (${originalName}).`,
    'Preserve factual numbers, names, dates, and error messages accurately in plain text or Markdown.',
    'Do not invent information that is not visible in the file.',
  ].join('\n');

  const response = await aiClient.models.generateContent({
    model: model || env.GEMINI_MODEL || 'gemini-2.5-flash',
    contents: [
      {
        role: 'user',
        parts: [
          { text: prompt },
          {
            inlineData: {
              mimeType,
              data: buffer.toString('base64'),
            },
          },
        ],
      },
    ],
  });

  const text = normalizeExtractedText(response?.text || '');
  if (!text) {
    const err = new Error('No readable text or visual details could be extracted from this file.');
    err.statusCode = 422;
    throw err;
  }

  return {
    pages: [{ pageNumber: null, text: text.slice(0, MAX_EXTRACTED_CHARS) }],
    pageCount: null,
    extractionMethod: 'gemini-vision',
  };
}

/**
 * Extracts normalized text pages from PDF, DOCX, TXT, MD, CSV, or image buffers.
 */
export async function extractTextFromBuffer({
  buffer,
  originalName = '',
  mimeType = '',
  aiClient = null,
  model = '',
}) {
  if (!Buffer.isBuffer(buffer) || buffer.length === 0) {
    const err = new Error('Uploaded file is empty.');
    err.statusCode = 400;
    throw err;
  }

  const extension = extname(originalName).toLowerCase();
  const resolvedMime = resolveRagMimeType(originalName, mimeType);

  if (['.txt', '.md', '.markdown', '.csv'].includes(extension)) {
    const text = normalizeExtractedText(buffer.toString('utf8'));
    if (!text) {
      const err = new Error('The text file is empty or contains no readable content.');
      err.statusCode = 422;
      throw err;
    }
    return {
      pages: [{ pageNumber: null, text: text.slice(0, MAX_EXTRACTED_CHARS) }],
      pageCount: null,
      extractionMethod: 'plain-text',
    };
  }

  if (extension === '.docx') {
    const result = await mammoth.extractRawText({ buffer });
    const text = normalizeExtractedText(result?.value || '');
    if (!text) {
      const err = new Error('No readable text could be extracted from the DOCX file.');
      err.statusCode = 422;
      throw err;
    }
    return {
      pages: [{ pageNumber: null, text: text.slice(0, MAX_EXTRACTED_CHARS) }],
      pageCount: null,
      extractionMethod: 'docx',
    };
  }

  if (extension === '.pdf' || resolvedMime === 'application/pdf') {
    let parsedPages = [];
    let totalPages = 0;

    try {
      const result = await extractText(new Uint8Array(buffer), { mergePages: false });
      totalPages = Number(result?.totalPages) || 0;
      parsedPages = Array.isArray(result?.text)
        ? result.text
            .map((pageText, index) => ({
              pageNumber: index + 1,
              text: normalizeExtractedText(pageText),
            }))
            .filter((page) => Boolean(page.text))
        : [];
    } catch {
      parsedPages = [];
    }

    const totalTextLen = parsedPages.reduce((sum, page) => sum + page.text.length, 0);
    if (totalTextLen >= MIN_PDF_TEXT_CHARS) {
      let remaining = MAX_EXTRACTED_CHARS;
      const boundedPages = [];
      for (const page of parsedPages) {
        if (remaining <= 0) break;
        const clipped = page.text.slice(0, remaining);
        boundedPages.push({ pageNumber: page.pageNumber, text: clipped });
        remaining -= clipped.length;
      }
      return {
        pages: boundedPages,
        pageCount: totalPages || boundedPages.length,
        extractionMethod: 'pdf-text',
      };
    }

    if (aiClient) {
      return extractWithGeminiMultimodal({
        aiClient,
        buffer,
        mimeType: 'application/pdf',
        originalName,
        model,
      });
    }

    const err = new Error('No readable text found in PDF.');
    err.statusCode = 422;
    throw err;
  }

  if (['.jpg', '.jpeg', '.png'].includes(extension) || resolvedMime.startsWith('image/')) {
    return extractWithGeminiMultimodal({
      aiClient,
      buffer,
      mimeType: resolvedMime.startsWith('image/') ? resolvedMime : 'image/png',
      originalName,
      model,
    });
  }

  const err = new Error(`Unsupported file format for RAG extraction: ${extension || resolvedMime}`);
  err.statusCode = 400;
  throw err;
}
