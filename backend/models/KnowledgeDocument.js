import mongoose from 'mongoose';

const knowledgeDocumentSchema = new mongoose.Schema(
  {
    title: {
      type: String,
      required: [true, 'Document title is required'],
      trim: true,
      maxlength: [200, 'Document title cannot exceed 200 characters'],
    },
    originalName: {
      type: String,
      required: true,
      trim: true,
    },
    mimeType: {
      type: String,
      required: true,
      trim: true,
    },
    size: {
      type: Number,
      required: true,
      min: 0,
    },
    sourceType: {
      type: String,
      enum: ['standalone', 'task-report'],
      required: true,
      default: 'standalone',
    },
    task: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Task',
      default: null,
      index: true,
    },
    uploadedBy: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      required: true,
      index: true,
    },
    fileUrl: {
      type: String,
      default: '',
    },
    status: {
      type: String,
      enum: ['ready', 'failed'],
      default: 'ready',
    },
    extractionMethod: {
      type: String,
      enum: ['pdf-text', 'docx', 'plain-text', 'gemini-vision'],
      required: true,
    },
    pageCount: {
      type: Number,
      default: null,
    },
    chunkCount: {
      type: Number,
      default: 0,
      min: 0,
    },
    characterCount: {
      type: Number,
      default: 0,
      min: 0,
    },
    embeddingModel: {
      type: String,
      default: 'gemini-embedding-001',
    },
    errorMessage: {
      type: String,
      default: '',
    },
  },
  { timestamps: true }
);

knowledgeDocumentSchema.index({ uploadedBy: 1, createdAt: -1 });
knowledgeDocumentSchema.index({ task: 1, sourceType: 1 });

const KnowledgeDocument = mongoose.model('KnowledgeDocument', knowledgeDocumentSchema);

export default KnowledgeDocument;
