# Contributing to SceneSense AI 🤝

First off, thank you for considering contributing to SceneSense AI! It's people like you that make this project better for everyone.

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Development Setup](#development-setup)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Commit Message Guidelines](#commit-message-guidelines)

## 📜 Code of Conduct

This project and everyone participating in it is governed by our commitment to providing a welcoming and inspiring community for all. Please be respectful and constructive in all interactions.

## 🎯 How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When creating a bug report, include:

- **Clear title and description**
- **Steps to reproduce** the issue
- **Expected behavior** vs **actual behavior**
- **Screenshots** if applicable
- **Environment details** (OS, Python version, GPU/CPU, etc.)
- **Error messages** or logs

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, include:

- **Clear title and description**
- **Use case** — explain why this would be useful
- **Possible implementation** if you have ideas
- **Alternatives** you've considered

### Pull Requests

We actively welcome your pull requests! Here are areas where contributions are especially valuable:

- 🐛 Bug fixes
- ✨ New features (object detection models, analysis algorithms, etc.)
- 📝 Documentation improvements
- 🎨 UI/UX enhancements
- ⚡ Performance optimizations
- 🧪 Test coverage improvements

## 🛠️ Development Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- Git
- GPU recommended (but not required)

### Setting Up Your Development Environment

1. **Fork and clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/SceneSense-AI.git
cd SceneSense-AI
```

2. **Create a new branch**

```bash
git checkout -b feature/your-feature-name
```

3. **Set up Python environment**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r SceneSense/backend/requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

4. **Download models**

```bash
python SceneSense/scripts/download_models.py
```

5. **Set up frontend**

```bash
cd SceneSense/frontend
npm install
```

6. **Run tests**

```bash
# Backend tests
python SceneSense/scripts/test_pipeline.py

# Frontend tests (if available)
cd SceneSense/frontend
npm test
```

## 🔄 Pull Request Process

1. **Ensure your code follows the project's coding standards**
2. **Update documentation** if you're changing functionality
3. **Add tests** for new features
4. **Ensure all tests pass**
5. **Update the README.md** if needed
6. **Keep commits clean and focused**

### PR Checklist

- [ ] Code follows the project's style guidelines
- [ ] Self-review of code completed
- [ ] Comments added for complex logic
- [ ] Documentation updated
- [ ] No new warnings generated
- [ ] Tests added/updated and passing
- [ ] Dependent changes merged and published

## 📏 Coding Standards

### Python (Backend)

- Follow **PEP 8** style guide
- Use **type hints** where applicable
- Write **docstrings** for functions and classes
- Keep functions **small and focused**
- Use **meaningful variable names**

```python
def analyze_environment(frame: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Analyze environmental features from a video frame.
    
    Args:
        frame: Input image as numpy array (BGR format)
        threshold: Confidence threshold for detections (0.0-1.0)
        
    Returns:
        Dictionary containing environmental analysis results
    """
    # Implementation here
    pass
```

### TypeScript (Frontend)

- Follow **TypeScript best practices**
- Use **functional components** with hooks
- Keep components **small and reusable**
- Use **meaningful prop names**
- Write **JSDoc comments** for complex logic

```typescript
interface AnalysisPanelProps {
  /** Current analysis results from the backend */
  analysis: SceneAnalysis | null;
  /** Whether analysis is currently in progress */
  isAnalyzing: boolean;
}

/**
 * Displays real-time scene analysis results
 */
export const AnalysisPanel: React.FC<AnalysisPanelProps> = ({ 
  analysis, 
  isAnalyzing 
}) => {
  // Implementation here
};
```

### General Guidelines

- **DRY**: Don't Repeat Yourself
- **KISS**: Keep It Simple, Stupid
- **YAGNI**: You Aren't Gonna Need It
- Write **self-documenting code**
- Optimize for **readability over cleverness**

## 📝 Commit Message Guidelines

We follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

### Examples

```
feat(backend): add rain detection using pixel analysis

Implemented a new algorithm to detect rain based on sky color
and cloud coverage analysis. Improves weather detection accuracy
by 15%.

Closes #123
```

```
fix(frontend): resolve video stream reconnection issue

Fixed WebSocket reconnection logic that was causing dropped
frames during network interruptions.

Fixes #456
```

## 🧪 Testing

### Backend Testing

```bash
# Run pipeline test
python SceneSense/scripts/test_pipeline.py

# Test with specific image
python SceneSense/scripts/test_pipeline.py --image test.jpg
```

### Frontend Testing

```bash
cd SceneSense/frontend
npm run build  # Ensure build succeeds
```

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [React Documentation](https://react.dev/)
- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [CLIP Paper](https://arxiv.org/abs/2103.00020)

## ❓ Questions?

Feel free to:
- Open an issue with the `question` label
- Reach out via email: mnmukadam04@gmail.com
- Start a discussion in the Discussions tab

## 🌟 Recognition

Contributors will be recognized in the project README. Thank you for making SceneSense AI better!

---

<div align="center">
  Happy Contributing! 🎉
</div>
