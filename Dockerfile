# 1. Use a lightweight Python version
FROM python:3.9-slim

# 2. Set the working folder inside the container
WORKDIR /app

# 3. Copy the grocery list (requirements) into the container
COPY requirements.txt .

# 4. Install dependencies (This happens inside the container)
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your entire project code into the container
COPY . .

# 6. Open the door for Streamlit
EXPOSE 8501

# 7. Run the app when the container starts
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0"]