# Contributing to Guitar Groove Deviance

Thank you for your interest in contributing to Guitar Groove Deviance! This document provides guidelines for contributing to the project.

## 🚀 Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/yourusername/guitar-groove-deviance.git
   cd guitar-groove-deviance
   ```
3. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🛠️ Development Setup

1. Install development dependencies:
   ```bash
   pip install -r requirements.txt
   pip install pytest black flake8 mypy
   ```

2. Run tests:
   ```bash
   python -m pytest tests/
   ```

3. Format code:
   ```bash
   black src/ main.py
   ```

4. Check linting:
   ```bash
   flake8 src/ main.py
   ```

## 📝 How to Contribute

### Reporting Issues

- Use the GitHub issue tracker
- Provide a clear description of the problem
- Include steps to reproduce the issue
- Specify your Python version and operating system

### Suggesting Features

- Open a GitHub issue with the "enhancement" label
- Describe the feature and its potential benefits
- Consider the impact on existing functionality

### Code Contributions

1. Create a new branch for your feature/fix:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes following the coding standards:
   - Use meaningful variable and function names
   - Add docstrings to functions and classes
   - Include type hints where appropriate
   - Write tests for new functionality

3. Test your changes:
   ```bash
   python -m pytest tests/
   python main.py --help  # Test CLI functionality
   ```

4. Commit your changes:
   ```bash
   git add .
   git commit -m "Add: brief description of changes"
   ```

5. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

6. Create a Pull Request on GitHub

## 📋 Coding Standards

### Python Code Style

- Follow PEP 8 guidelines
- Use type hints for function parameters and return values
- Write docstrings for all public functions and classes
- Keep functions small and focused
- Use meaningful variable names

### Example:

```python
def extract_features(self, audio: np.ndarray) -> np.ndarray:
    """
    Extract comprehensive audio features using librosa.
    
    Args:
        audio: Audio signal as numpy array
        
    Returns:
        Feature vector combining multiple audio features
    """
    # Implementation here
    pass
```

### File Organization

- Keep related functionality in the same module
- Use clear, descriptive file names
- Separate concerns (e.g., data processing, model training, visualization)
- Add `__init__.py` files to make directories Python packages

## 🧪 Testing

### Writing Tests

- Create test files in a `tests/` directory
- Use descriptive test function names
- Test both success and failure cases
- Mock external dependencies when appropriate

### Example Test:

```python
import pytest
import numpy as np
from src.embeddings import AudioEmbeddingExtractor

def test_embedding_extraction():
    """Test that embedding extraction returns correct dimensions."""
    extractor = AudioEmbeddingExtractor()
    # Create test audio
    audio = np.random.randn(22050)  # 1 second of audio
    features = extractor.extract_features(audio)
    assert features.shape[0] == 38  # Expected feature dimension
```

## 📚 Documentation

### Code Documentation

- Write clear docstrings for all public functions
- Include examples in docstrings where helpful
- Update README.md for significant changes
- Add comments for complex algorithms

### README Updates

- Update installation instructions if dependencies change
- Add new usage examples
- Update the feature list for new capabilities
- Keep the table of contents current

## 🔄 Pull Request Process

1. **Before submitting:**
   - Ensure all tests pass
   - Run code formatting tools
   - Update documentation if needed
   - Test the CLI functionality

2. **Pull Request description should include:**
   - Summary of changes
   - Motivation for the changes
   - Any breaking changes
   - Testing instructions
   - Screenshots for UI changes

3. **Review process:**
   - Maintainers will review the code
   - Address any feedback promptly
   - Keep the PR focused on a single feature/fix

## 🐛 Bug Reports

When reporting bugs, please include:

- **Environment**: Python version, OS, package versions
- **Steps to reproduce**: Clear, numbered steps
- **Expected behavior**: What should happen
- **Actual behavior**: What actually happens
- **Error messages**: Full traceback if applicable
- **Sample data**: If possible, provide a minimal example

## 💡 Feature Requests

When suggesting features:

- **Use case**: Describe the problem you're trying to solve
- **Proposed solution**: Your idea for how to address it
- **Alternatives**: Other approaches you've considered
- **Additional context**: Any other relevant information

## 📞 Getting Help

- Check existing issues and discussions
- Join our community discussions
- Contact maintainers for urgent issues

## 🎯 Areas for Contribution

- **Audio processing**: Improve feature extraction algorithms
- **Model architectures**: Experiment with different autoencoder designs
- **Visualization**: Enhance plotting and reporting capabilities
- **Performance**: Optimize for larger datasets
- **Documentation**: Improve guides and examples
- **Testing**: Add more comprehensive test coverage

## 📄 License

By contributing to Guitar Groove Deviance, you agree that your contributions will be licensed under the MIT License.

Thank you for contributing! 🎸
