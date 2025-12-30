"""
Tests for AI Agent tool functions.

Tests the core tool implementations:
- Calculator tool
- CurrentTime tool
- File reader tools (from examples)
- Unit converter (from custom_tools)
"""

import pytest
from datetime import datetime
from pathlib import Path
import tempfile
import os


# =============================================================================
# Calculator Tool Tests
# =============================================================================

class TestCalculatorTool:
    """Tests for the calculator tool function."""

    def calculator(self, expression: str) -> str:
        """Calculator implementation matching the agents."""
        try:
            result = eval(expression)
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    def test_basic_addition(self):
        """Test simple addition."""
        assert self.calculator("2 + 2") == "4"

    def test_basic_subtraction(self):
        """Test simple subtraction."""
        assert self.calculator("10 - 3") == "7"

    def test_basic_multiplication(self):
        """Test simple multiplication."""
        assert self.calculator("6 * 7") == "42"

    def test_basic_division(self):
        """Test simple division."""
        assert self.calculator("100 / 4") == "25.0"

    def test_complex_expression(self):
        """Test complex mathematical expression."""
        assert self.calculator("42 * 17 + 100") == "814"

    def test_floating_point(self):
        """Test floating point calculations."""
        result = float(self.calculator("3.14 * 2"))
        assert abs(result - 6.28) < 0.001

    def test_exponentiation(self):
        """Test power operations."""
        assert self.calculator("2 ** 10") == "1024"

    def test_parentheses(self):
        """Test order of operations with parentheses."""
        assert self.calculator("(2 + 3) * 4") == "20"

    def test_division_by_zero(self):
        """Test division by zero returns error."""
        result = self.calculator("1 / 0")
        assert "Error" in result or "division by zero" in result.lower()

    def test_invalid_expression(self):
        """Test invalid expression returns error."""
        result = self.calculator("2 +* 2")  # Invalid syntax
        assert "Error" in result

    def test_percentage_calculation(self):
        """Test percentage-like calculations."""
        # Calculate 5% of 1000
        assert self.calculator("1000 * 0.05") == "50.0"

    def test_negative_numbers(self):
        """Test negative number handling."""
        assert self.calculator("-5 + 10") == "5"
        assert self.calculator("5 * -3") == "-15"


# =============================================================================
# CurrentTime Tool Tests
# =============================================================================

class TestCurrentTimeTool:
    """Tests for the current time tool function."""

    def get_current_time(self, query: str = "") -> str:
        """CurrentTime implementation matching the agents."""
        now = datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S")

    def test_returns_string(self):
        """Test that time returns a string."""
        result = self.get_current_time()
        assert isinstance(result, str)

    def test_format_correct(self):
        """Test time format is YYYY-MM-DD HH:MM:SS."""
        result = self.get_current_time()
        # Should match format like "2024-12-30 10:30:45"
        parts = result.split(" ")
        assert len(parts) == 2

        date_part = parts[0]
        time_part = parts[1]

        # Check date format
        date_components = date_part.split("-")
        assert len(date_components) == 3
        assert len(date_components[0]) == 4  # Year
        assert len(date_components[1]) == 2  # Month
        assert len(date_components[2]) == 2  # Day

        # Check time format
        time_components = time_part.split(":")
        assert len(time_components) == 3

    def test_ignores_input(self):
        """Test that input parameter is ignored."""
        result1 = self.get_current_time()
        result2 = self.get_current_time("some random input")
        # Both should return current time (may differ by seconds)
        assert result1[:16] == result2[:16]  # Compare up to minutes

    def test_returns_current_date(self):
        """Test that returned date is today."""
        result = self.get_current_time()
        today = datetime.now().strftime("%Y-%m-%d")
        assert result.startswith(today)


# =============================================================================
# File Reader Tool Tests (from examples/agent_file_reader.py)
# =============================================================================

class TestFileReaderTool:
    """Tests for file reader tool functions."""

    def read_file(self, file_path: str) -> str:
        """Read file implementation matching agent_file_reader.py."""
        try:
            path = Path(file_path.strip())

            if not path.exists():
                return f"Error: File not found: {file_path}"

            if not path.is_file():
                return f"Error: Not a file: {file_path}"

            size = path.stat().st_size
            if size > 100 * 1024:
                return f"Error: File too large ({size} bytes). Max 100KB."

            content = path.read_text(encoding='utf-8')
            lines = len(content.splitlines())
            words = len(content.split())

            return (
                f"File: {path.name}\n"
                f"Lines: {lines}, Words: {words}, Size: {size} bytes\n"
                f"\n--- Content ---\n{content}"
            )
        except UnicodeDecodeError:
            return "Error: File is not a text file"
        except Exception as e:
            return f"Error reading file: {e}"

    def list_files(self, directory: str) -> str:
        """List files implementation matching agent_file_reader.py."""
        try:
            path = Path(directory.strip() if directory.strip() else '.')

            if not path.exists():
                return f"Error: Directory not found: {directory}"

            if not path.is_dir():
                return f"Error: Not a directory: {directory}"

            files = list(path.iterdir())

            if not files:
                return f"Directory is empty: {directory}"

            result = [f"Files in {path.absolute()}:\n"]
            for f in sorted(files):
                if f.is_file():
                    size = f.stat().st_size
                    result.append(f"  [FILE] {f.name} ({size} bytes)")
                else:
                    result.append(f"  [DIR]  {f.name}/")

            return "\n".join(result)
        except Exception as e:
            return f"Error listing files: {e}"

    def test_read_existing_file(self):
        """Test reading an existing file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Hello, World!\nThis is a test file.")
            temp_path = f.name

        try:
            result = self.read_file(temp_path)
            assert "Hello, World!" in result
            assert "Lines: 2" in result
            assert "Words:" in result
        finally:
            os.unlink(temp_path)

    def test_read_nonexistent_file(self):
        """Test reading a file that doesn't exist."""
        result = self.read_file("/nonexistent/path/to/file.txt")
        assert "Error: File not found" in result

    def test_read_directory_as_file(self):
        """Test that reading a directory returns error."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.read_file(temp_dir)
            assert "Error: Not a file" in result

    def test_list_files_in_directory(self):
        """Test listing files in a directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create some test files
            Path(temp_dir, "file1.txt").write_text("test1")
            Path(temp_dir, "file2.txt").write_text("test2")
            Path(temp_dir, "subdir").mkdir()

            result = self.list_files(temp_dir)
            assert "[FILE] file1.txt" in result
            assert "[FILE] file2.txt" in result
            assert "[DIR]  subdir/" in result

    def test_list_nonexistent_directory(self):
        """Test listing a directory that doesn't exist."""
        result = self.list_files("/nonexistent/directory")
        assert "Error: Directory not found" in result

    def test_list_file_as_directory(self):
        """Test that listing a file as directory returns error."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name

        try:
            result = self.list_files(temp_path)
            assert "Error: Not a directory" in result
        finally:
            os.unlink(temp_path)


# =============================================================================
# Unit Converter Tool Tests (from examples/custom_tools.py)
# =============================================================================

class TestUnitConverterTool:
    """Tests for unit converter tool from custom_tools.py."""

    def unit_converter(self, value: float, from_unit: str, to_unit: str) -> str:
        """Unit converter implementation matching custom_tools.py."""
        from_unit = from_unit.lower().strip()
        to_unit = to_unit.lower().strip()

        if from_unit == "celsius" and to_unit == "fahrenheit":
            result = (value * 9/5) + 32
            return f"{value}°C = {result:.2f}°F"
        elif from_unit == "fahrenheit" and to_unit == "celsius":
            result = (value - 32) * 5/9
            return f"{value}°F = {result:.2f}°C"
        elif from_unit == "km" and to_unit == "miles":
            result = value * 0.621371
            return f"{value} km = {result:.2f} miles"
        elif from_unit == "miles" and to_unit == "km":
            result = value * 1.60934
            return f"{value} miles = {result:.2f} km"
        else:
            return f"Cannot convert from {from_unit} to {to_unit}"

    def test_celsius_to_fahrenheit(self):
        """Test Celsius to Fahrenheit conversion."""
        result = self.unit_converter(0, "celsius", "fahrenheit")
        assert "32.00°F" in result

        result = self.unit_converter(100, "celsius", "fahrenheit")
        assert "212.00°F" in result

        result = self.unit_converter(25, "celsius", "fahrenheit")
        assert "77.00°F" in result

    def test_fahrenheit_to_celsius(self):
        """Test Fahrenheit to Celsius conversion."""
        result = self.unit_converter(32, "fahrenheit", "celsius")
        assert "0.00°C" in result

        result = self.unit_converter(212, "fahrenheit", "celsius")
        assert "100.00°C" in result

    def test_km_to_miles(self):
        """Test kilometers to miles conversion."""
        result = self.unit_converter(10, "km", "miles")
        assert "6.21" in result

    def test_miles_to_km(self):
        """Test miles to kilometers conversion."""
        result = self.unit_converter(10, "miles", "km")
        assert "16.09" in result

    def test_unsupported_conversion(self):
        """Test unsupported conversion returns error message."""
        result = self.unit_converter(10, "meters", "feet")
        assert "Cannot convert" in result

    def test_case_insensitive(self):
        """Test that unit names are case insensitive."""
        result1 = self.unit_converter(25, "CELSIUS", "FAHRENHEIT")
        result2 = self.unit_converter(25, "celsius", "fahrenheit")
        assert result1 == result2


# =============================================================================
# Safe Division Tool Tests (from examples/custom_tools.py)
# =============================================================================

class TestSafeDivisionTool:
    """Tests for safe division tool from custom_tools.py."""

    def safe_divide(self, expression: str) -> str:
        """Safe divide implementation matching custom_tools.py."""
        try:
            parts = expression.split('/')
            if len(parts) != 2:
                return "Error: Use format 'numerator / denominator' like '10 / 2'"

            numerator = float(parts[0].strip())
            denominator = float(parts[1].strip())

            if denominator == 0:
                return "Error: Cannot divide by zero!"

            result = numerator / denominator
            return f"{numerator} / {denominator} = {result:.4f}"
        except ValueError:
            return "Error: Both values must be numbers"
        except Exception as e:
            return f"Error: {e}"

    def test_valid_division(self):
        """Test valid division."""
        result = self.safe_divide("100 / 4")
        assert "25.0000" in result

    def test_division_by_zero(self):
        """Test division by zero is handled."""
        result = self.safe_divide("100 / 0")
        assert "Cannot divide by zero" in result

    def test_invalid_format(self):
        """Test invalid format returns error."""
        result = self.safe_divide("100")
        assert "Error" in result

    def test_non_numeric_values(self):
        """Test non-numeric values return error."""
        result = self.safe_divide("abc / def")
        assert "Error" in result

    def test_floating_point_division(self):
        """Test floating point division."""
        result = self.safe_divide("7 / 3")
        assert "2.3333" in result
