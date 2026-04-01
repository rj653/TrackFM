.PHONY: clean format lint check fix

clean:
	@echo "Cleaning training artifacts..."
	@rm -rf checkpoints/dit_final
	@rm -rf checkpoints/training
	@rm -rf data/prepared
	@echo "✓ Cleaned: checkpoints/dit_final, checkpoints/training, data/prepared"

# Format code with ruff
format:
	@echo "Formatting code with ruff..."
	@uv run ruff format .
	@echo "✓ Code formatted"

# Lint code with ruff
lint:
	@echo "Linting code with ruff..."
	@uv run ruff check .
	@echo "✓ Linting complete"

# Check code (format + lint) without fixing
check:
	@echo "Checking code..."
	@uv run ruff format --check .
	@uv run ruff check .
	@echo "✓ Check complete"

# Auto-fix issues
fix:
	@echo "Auto-fixing issues..."
	@uv run ruff check --fix .
	@uv run ruff format .
	@echo "✓ Fixed and formatted"
