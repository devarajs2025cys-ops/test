import { readFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { env } from 'node:process';
import { GoogleGenAI } from '@google/genai';
import mongoose from 'mongoose';
import logger from '../config/logger.js';
import { MAX_RAG_FILE_SIZE, resolveRagMimeType } from '../config/ragUploadConfig.js';
import { UPLOAD_DIRECTORY } from '../config/uploadConfig.js';
import DocumentChunk from '../models/DocumentChunk.js';
import KnowledgeDocument from '../models/KnowledgeDocument.js';
import Task from '../models/Task.js';
import { normalizeUserRole } from '../models/User.js';
import { extractTextFromBuffer, normalizeExtractedText } from './documentExtractorService.js';
import { buildTaskAccessFilter, isTaskPermittedForUser, sameId } from './taskAccessService.js';

const DEFAULT_EMBEDDING_MODEL = 'gemini-embedding-001';
const DEFAULT_EMBEDDING_DIMENSIONS = 768;
const DEFAULT_GENERATION_MODEL = 'gemini-2.5-flash';
const EMBEDDING_BATCH_SIZE = 20;
const MAX_CHUNKS_PER_DOCUMENT = 150;

const STOPWORDS = new Set([
  'the',
  'and',
  'for',
  'with',
  'that',
  'this',
  'from',
  'are',
  'was',
  'were',
  'what',
  'when',
  'where',
  'which',
  'who',
  'how',
  'why',
  'about',
  'into',
  'have',
  'has',
  'had',
  'does',
  'did',
  'can',
  'could',
  'should',
  'would',
  'there',
  'their',
]);

export function getGeminiClient(app) {
  if (app?.locals?.geminiClient) {
    return app.locals.geminiClient;
  }
  const apiKey = env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    return null;
  }
  return new GoogleGenAI({ apiKey });
}

function requireGeminiClient(app) {
  const client = getGeminiClient(app);
  if (!client) {
    const err = new Error('Gemini is not configured. Set GEMINI_API_KEY on the backend.');
    err.statusCode = 503;
    throw err;
  }
  return client;
}

function findCleanSplitIndex(text, start, targetEnd) {
  if (targetEnd >= text.length) return text.length;
  const minCut = start + Math.floor((targetEnd - start) * 0.55);

  const paragraphCut = text.lastIndexOf('\n\n', targetEnd);
  if (paragraphCut >= minCut) return paragraphCut + 2;

  const lineCut = text.lastIndexOf('\n', targetEnd);
  if (lineCut >= minCut) return lineCut + 1;

  const sentenceCut = Math.max(
    text.lastIndexOf('. ', targetEnd),
    text.lastIndexOf('? ', targetEnd),
    text.lastIndexOf('! ', targetEnd)
  );
  if (sentenceCut >= minCut) return sentenceCut + 2;

  const spaceCut = text.lastIndexOf(' ', targetEnd);
  if (spaceCut >= minCut) return spaceCut + 1;

  return targetEnd;
}

/**
 * Splits extracted document pages into overlapping chunks while preserving page numbers.
 */
export function chunkDocumentPages(
  pages,
  { chunkSize = 1000, chunkOverlap = 200, maxChunks = MAX_CHUNKS_PER_DOCUMENT } = {}
) {
  const chunks = [];
  let chunkIndex = 0;

  for (const page of pages || []) {
    const text = normalizeExtractedText(page?.text || '');
    if (!text) continue;

    let cursor = 0;
    while (cursor < text.length && chunks.length < maxChunks) {
      const targetEnd = Math.min(cursor + chunkSize, text.length);
      const end = findCleanSplitIndex(text, cursor, targetEnd);
      const slice = text.slice(cursor, end).trim();

      if (slice) {
        chunks.push({
          chunkIndex,
          pageNumber: page?.pageNumber ?? null,
          content: slice,
          tokenEstimate: Math.max(1, Math.ceil(slice.length / 4)),
        });
        chunkIndex += 1;
      }

      if (end >= text.length) break;
      const nextCursor = Math.max(cursor + 1, end - chunkOverlap);
      cursor = nextCursor;
    }

    if (chunks.length >= maxChunks) break;
  }

  return chunks;
}

function extractEmbeddingVectors(response, expectedCount) {
  if (Array.isArray(response?.embeddings) && response.embeddings.length > 0) {
    return response.embeddings.map((item) => {
      if (!Array.isArray(item?.values) || item.values.length === 0) {
        throw new Error('Gemini returned an invalid embedding vector.');
      }
      return item.values;
    });
  }

  if (expectedCount === 1 && Array.isArray(response?.embedding?.values)) {
    return [response.embedding.values];
  }

  throw new Error('Gemini returned an empty embedding response.');
}

async function embedTexts(aiClient, texts, { taskType }) {
  const model = env.GEMINI_EMBEDDING_MODEL?.trim() || DEFAULT_EMBEDDING_MODEL;
  const outputDimensionality =
    Number(env.GEMINI_EMBEDDING_DIMENSIONS) || DEFAULT_EMBEDDING_DIMENSIONS;
  const vectors = [];

  for (let i = 0; i < texts.length; i += EMBEDDING_BATCH_SIZE) {
    const batch = texts.slice(i, i + EMBEDDING_BATCH_SIZE);
    const response = await aiClient.models.embedContent({
      model,
      contents: batch.length === 1 ? batch[0] : batch,
      config: {
        taskType,
        outputDimensionality,
      },
    });
    const batchVectors = extractEmbeddingVectors(response, batch.length);
    if (batchVectors.length !== batch.length) {
      throw new Error(
        `Embedding count mismatch: expected ${batch.length}, received ${batchVectors.length}.`
      );
    }
    vectors.push(...batchVectors);
  }

  return { model, vectors };
}

export function cosineSimilarity(vecA, vecB) {
  if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < vecA.length; i += 1) {
    const a = Number(vecA[i]) || 0;
    const b = Number(vecB[i]) || 0;
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }

  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function tokenizeKeywords(text) {
  const matches = String(text || '')
    .toLowerCase()
    .match(/[a-z0-9_-]{3,}/g);
  if (!matches) return [];
  return [...new Set(matches.filter((token) => !STOPWORDS.has(token)))];
}

function computeLexicalOverlap(queryTokens, content) {
  if (queryTokens.length === 0) return 0;
  const lower = String(content || '').toLowerCase();
  let hits = 0;
  for (const token of queryTokens) {
    if (lower.includes(token)) hits += 1;
  }
  return hits / queryTokens.length;
}

export function formatKnowledgeDocument(doc, taskMap = null) {
  const taskId = doc.task ? String(doc.task) : null;
  const taskInfo = taskId && taskMap ? taskMap.get(taskId) : null;

  return {
    id: String(doc._id),
    title: doc.title,
    originalName: doc.originalName,
    mimeType: doc.mimeType,
    size: doc.size,
    sourceType: doc.sourceType,
    taskId,
    taskTitle: taskInfo?.title || null,
    uploadedBy: doc.uploadedBy ? String(doc.uploadedBy) : null,
    fileUrl: doc.fileUrl || '',
    status: doc.status,
    extractionMethod: doc.extractionMethod,
    pageCount: doc.pageCount ?? null,
    chunkCount: doc.chunkCount ?? 0,
    characterCount: doc.characterCount ?? 0,
    embeddingModel: doc.embeddingModel || DEFAULT_EMBEDDING_MODEL,
    createdAt: doc.createdAt,
    updatedAt: doc.updatedAt,
  };
}

/**
 * Deletes all KnowledgeDocument and DocumentChunk entries associated with a task report.
 */
export async function removeTaskRagDocuments(taskId) {
  if (!taskId) return;
  const docs = await KnowledgeDocument.find({ task: taskId, sourceType: 'task-report' })
    .select('_id')
    .lean();
  if (docs.length === 0) return;

  const docIds = docs.map((d) => d._id);
  await Promise.all([
    DocumentChunk.deleteMany({ document: { $in: docIds } }),
    KnowledgeDocument.deleteMany({ _id: { $in: docIds } }),
  ]);
}

/**
 * Deletes a KnowledgeDocument and all its embedded chunks.
 */
export async function deleteKnowledgeDocumentById(documentId) {
  const deleted = await KnowledgeDocument.findByIdAndDelete(documentId);
  if (!deleted) return null;
  await DocumentChunk.deleteMany({ document: deleted._id });
  return deleted;
}

/**
 * Extracts text, chunks it, generates Gemini embeddings, and stores the RAG index in MongoDB.
 */
export async function indexBufferAsDocument({
  app,
  buffer,
  originalName,
  mimeType = '',
  size = 0,
  sourceType = 'standalone',
  taskId = null,
  uploadedBy,
  title = '',
  fileUrl = '',
}) {
  const aiClient = requireGeminiClient(app);
  const resolvedMime = resolveRagMimeType(originalName, mimeType);
  const extracted = await extractTextFromBuffer({
    buffer,
    originalName,
    mimeType: resolvedMime,
    aiClient,
  });

  const chunks = chunkDocumentPages(extracted.pages);
  if (chunks.length === 0) {
    const err = new Error('No indexable text chunks could be produced from this file.');
    err.statusCode = 422;
    throw err;
  }

  const { model: embeddingModel, vectors } = await embedTexts(
    aiClient,
    chunks.map((c) => c.content),
    { taskType: 'RETRIEVAL_DOCUMENT' }
  );

  if (sourceType === 'task-report' && taskId) {
    await removeTaskRagDocuments(taskId);
  }

  const totalChars = extracted.pages.reduce((sum, page) => sum + page.text.length, 0);
  const docTitle = String(title || '').trim() || originalName;

  const doc = await KnowledgeDocument.create({
    title: docTitle.slice(0, 200),
    originalName,
    mimeType: resolvedMime,
    size: size || buffer.length,
    sourceType,
    task: taskId || null,
    uploadedBy,
    fileUrl,
    status: 'ready',
    extractionMethod: extracted.extractionMethod,
    pageCount: extracted.pageCount,
    chunkCount: chunks.length,
    characterCount: totalChars,
    embeddingModel,
  });

  try {
    await DocumentChunk.insertMany(
      chunks.map((chunk, index) => ({
        document: doc._id,
        task: taskId || null,
        uploadedBy,
        chunkIndex: chunk.chunkIndex,
        pageNumber: chunk.pageNumber,
        content: chunk.content,
        embedding: vectors[index],
        tokenEstimate: chunk.tokenEstimate,
      }))
    );
  } catch (err) {
    await KnowledgeDocument.findByIdAndDelete(doc._id).catch(() => {});
    throw err;
  }

  return formatKnowledgeDocument(doc);
}

/**
 * Best-effort RAG indexing triggered when a task report is uploaded; never fails the report upload.
 */
export async function indexTaskReportBestEffort({
  app,
  buffer,
  reportFile,
  task,
  userId,
}) {
  if (!getGeminiClient(app)) {
    return { indexed: false, document: null, reason: 'Gemini API key is not configured.' };
  }

  try {
    const document = await indexBufferAsDocument({
      app,
      buffer,
      originalName: reportFile.originalName,
      mimeType: reportFile.mimeType,
      size: reportFile.size,
      sourceType: 'task-report',
      taskId: task._id,
      uploadedBy: userId,
      title: `${task.title} — ${reportFile.originalName}`,
      fileUrl: reportFile.url || '',
    });
    return { indexed: true, document, reason: '' };
  } catch (err) {
    logger.warn('Best-effort task report RAG indexing skipped', {
      taskId: String(task._id),
      originalName: reportFile?.originalName,
      reason: err.message,
    });
    return { indexed: false, document: null, reason: err.message };
  }
}

async function loadTaskReportBuffer(reportFile) {
  if (reportFile?.filename) {
    return readFile(join(UPLOAD_DIRECTORY, basename(reportFile.filename)));
  }

  const url = String(reportFile?.url || '').trim();
  if (!url) {
    const err = new Error('Task report file has no readable source URL.');
    err.statusCode = 400;
    throw err;
  }

  let parsedUrl;
  try {
    parsedUrl = new URL(url);
  } catch {
    const err = new Error('Task report file URL is not remotely fetchable.');
    err.statusCode = 400;
    throw err;
  }

  if (parsedUrl.protocol !== 'https:' || !parsedUrl.hostname.endsWith('res.cloudinary.com')) {
    const err = new Error('Unsupported remote storage host for task report indexing.');
    err.statusCode = 400;
    throw err;
  }

  const response = await fetch(url, { signal: AbortSignal.timeout(15000) });
  if (!response.ok) {
    const err = new Error(`Could not fetch report file from storage (${response.status}).`);
    err.statusCode = 502;
    throw err;
  }

  const arrayBuffer = await response.arrayBuffer();
  if (arrayBuffer.byteLength > MAX_RAG_FILE_SIZE) {
    const err = new Error('Remote task report exceeds the 10 MB indexing limit.');
    err.statusCode = 413;
    throw err;
  }

  return Buffer.from(arrayBuffer);
}

/**
 * Fetches and indexes an already-attached task report into RAG.
 */
export async function indexExistingTaskReport({ app, task, user }) {
  if (!task?.reportFile) {
    const err = new Error('This task does not have an attached report file.');
    err.statusCode = 400;
    throw err;
  }

  const buffer = await loadTaskReportBuffer(task.reportFile);
  return indexBufferAsDocument({
    app,
    buffer,
    originalName: task.reportFile.originalName,
    mimeType: task.reportFile.mimeType,
    size: task.reportFile.size,
    sourceType: 'task-report',
    taskId: task._id,
    uploadedBy: user._id,
    title: `${task.title} — ${task.reportFile.originalName}`,
    fileUrl: task.reportFile.url || '',
  });
}

async function getAccessibleDocumentCriteria(user) {
  const role = normalizeUserRole(user?.role);
  if (role === 'Admin') {
    return {};
  }

  const taskFilter = buildTaskAccessFilter(user);
  const accessibleTasks = taskFilter
    ? await Task.find(taskFilter).select('_id').lean()
    : [];
  const taskIds = accessibleTasks.map((t) => t._id);

  return {
    $or: [
      { sourceType: 'standalone', uploadedBy: user._id },
      ...(taskIds.length > 0 ? [{ sourceType: 'task-report', task: { $in: taskIds } }] : []),
    ],
  };
}

/**
 * Lists all KnowledgeDocuments the authenticated user is permitted to inspect or query.
 */
export async function listAccessibleDocuments({ user, sourceType = '', taskId = '' }) {
  const accessCriteria = await getAccessibleDocumentCriteria(user);
  const clauses = [accessCriteria];

  if (sourceType === 'standalone' || sourceType === 'task-report') {
    clauses.push({ sourceType });
  }

  if (taskId) {
    if (!mongoose.isValidObjectId(taskId)) {
      const err = new Error('Invalid task identifier.');
      err.statusCode = 400;
      throw err;
    }
    const task = await Task.findById(taskId).lean();
    if (!task) {
      const err = new Error('Task not found.');
      err.statusCode = 404;
      throw err;
    }
    if (!isTaskPermittedForUser(task, user)) {
      const err = new Error('Forbidden: you do not have access to this task.');
      err.statusCode = 403;
      throw err;
    }
    clauses.push({ task: task._id });
  }

  const filter = clauses.length === 1 ? clauses[0] : { $and: clauses };
  const docs = await KnowledgeDocument.find(filter).sort({ createdAt: -1 }).lean();

  const taskIds = [...new Set(docs.map((d) => d.task).filter(Boolean).map(String))];
  const tasks =
    taskIds.length > 0
      ? await Task.find({ _id: { $in: taskIds } })
          .select('title')
          .lean()
      : [];
  const taskMap = new Map(tasks.map((t) => [String(t._id), t]));

  return docs.map((doc) => formatKnowledgeDocument(doc, taskMap));
}

export async function canUserManageDocument(doc, user) {
  const role = normalizeUserRole(user?.role);
  if (role === 'Admin') return true;
  if (doc.sourceType === 'standalone') {
    return sameId(doc.uploadedBy, user?._id);
  }
  if (doc.task) {
    const task = await Task.findById(doc.task).lean();
    return Boolean(task && isTaskPermittedForUser(task, user));
  }
  return sameId(doc.uploadedBy, user?._id);
}

/**
 * Retrieves top-K semantically matching chunks across permitted documents and generates a cited Gemini answer.
 */
export async function queryRagDocuments({
  app,
  user,
  question,
  documentIds = [],
  taskId = '',
  topK = 6,
}) {
  const aiClient = requireGeminiClient(app);
  const sanitizedQuestion = String(question || '')
    .normalize('NFC')
    .trim();

  if (!sanitizedQuestion) {
    const err = new Error('A question or analysis prompt is required.');
    err.statusCode = 400;
    throw err;
  }

  if (sanitizedQuestion.length > 4000) {
    const err = new Error('Question must be 4,000 characters or fewer.');
    err.statusCode = 413;
    throw err;
  }

  const accessCriteria = await getAccessibleDocumentCriteria(user);
  const docClauses = [accessCriteria, { status: 'ready' }];

  if (Array.isArray(documentIds) && documentIds.length > 0) {
    const validIds = documentIds.filter((id) => mongoose.isValidObjectId(id));
    if (validIds.length !== documentIds.length) {
      const err = new Error('One or more selected document IDs are invalid.');
      err.statusCode = 400;
      throw err;
    }
    docClauses.push({ _id: { $in: validIds } });
  }

  if (taskId) {
    if (!mongoose.isValidObjectId(taskId)) {
      const err = new Error('Invalid task identifier.');
      err.statusCode = 400;
      throw err;
    }
    const task = await Task.findById(taskId).lean();
    if (!task) {
      const err = new Error('Task not found.');
      err.statusCode = 404;
      throw err;
    }
    if (!isTaskPermittedForUser(task, user)) {
      const err = new Error('Forbidden: you do not have access to this task.');
      err.statusCode = 403;
      throw err;
    }
    docClauses.push({ task: task._id });
  }

  const candidateDocs = await KnowledgeDocument.find({ $and: docClauses }).lean();
  if (candidateDocs.length === 0) {
    const err = new Error(
      taskId
        ? 'No indexed report content found for this task yet. Upload or index a report file first.'
        : 'No indexed files available to search. Upload a document first.'
    );
    err.statusCode = 404;
    throw err;
  }

  const docMap = new Map(candidateDocs.map((d) => [String(d._id), d]));
  const chunks = await DocumentChunk.find({
    document: { $in: candidateDocs.map((d) => d._id) },
  }).lean();

  if (chunks.length === 0) {
    const err = new Error('Selected documents have no indexed text chunks.');
    err.statusCode = 422;
    throw err;
  }

  const { vectors } = await embedTexts(aiClient, [sanitizedQuestion], {
    taskType: 'RETRIEVAL_QUERY',
  });
  const queryVector = vectors[0];
  const queryTokens = tokenizeKeywords(sanitizedQuestion);
  const k = Math.min(Math.max(Number(topK) || 6, 1), 12);

  const ranked = chunks
    .map((chunk) => {
      const semanticScore = cosineSimilarity(queryVector, chunk.embedding);
      const lexicalScore = computeLexicalOverlap(queryTokens, chunk.content);
      const score =
        queryTokens.length > 0 ? semanticScore * 0.85 + lexicalScore * 0.15 : semanticScore;
      return { chunk, semanticScore, score };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, k);

  const contextBlocks = ranked
    .map(({ chunk }, index) => {
      const doc = docMap.get(String(chunk.document));
      const pageLabel = chunk.pageNumber ? `, page ${chunk.pageNumber}` : '';
      return `[${index + 1}] Source: "${doc?.title || doc?.originalName || 'Document'}" (${doc?.originalName || ''}${pageLabel})\n${chunk.content}`;
    })
    .join('\n\n---\n\n');

  const model = env.GEMINI_MODEL?.trim() || DEFAULT_GENERATION_MODEL;
  const ragPrompt = [
    'You are PulseWorks-AI File Analysis Assistant.',
    'Answer the user question using ONLY the numbered document excerpts provided below.',
    'Cite supporting sources inline using their excerpt numbers like [1] or [1][2].',
    'If the excerpts do not contain enough evidence to answer fully, clearly state what is missing without guessing.',
    'Keep the response clear, structured, and concise.',
    '',
    'Document Excerpts:',
    contextBlocks,
    '',
    `User Question: ${sanitizedQuestion}`,
  ].join('\n');

  const response = await aiClient.models.generateContent({
    model,
    contents: ragPrompt,
  });

  const answer = response?.text?.trim();
  if (!answer) {
    throw new Error('Gemini returned an empty analysis.');
  }

  const citations = ranked.map(({ chunk, score, semanticScore }, index) => {
    const doc = docMap.get(String(chunk.document));
    return {
      index: index + 1,
      documentId: String(chunk.document),
      documentTitle: doc?.title || doc?.originalName || 'Document',
      originalName: doc?.originalName || '',
      sourceType: doc?.sourceType || 'standalone',
      taskId: doc?.task ? String(doc.task) : null,
      pageNumber: chunk.pageNumber ?? null,
      chunkIndex: chunk.chunkIndex,
      score: Number(score.toFixed(4)),
      semanticScore: Number(semanticScore.toFixed(4)),
      excerpt:
        chunk.content.length > 320 ? `${chunk.content.slice(0, 320).trim()}...` : chunk.content,
    };
  });

  return {
    answer,
    citations,
    searchedDocumentsCount: candidateDocs.length,
    retrievedChunksCount: citations.length,
    model,
  };
}
