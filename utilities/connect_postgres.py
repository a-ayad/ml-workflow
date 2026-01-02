"""
Supabase PostgreSQL Direct Connection Example
Connect directly to Supabase database using psycopg2
"""

import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    print("Error: DATABASE_URL not found in .env file")
    print("Please create a .env file with your database connection string")
    exit(1)

if DATABASE_URL.startswith("http"):
    print("Error: DATABASE_URL is using an HTTPS URL. It must be a Postgres URL like:")
    print("  postgresql://postgres:<password>@db.<project>.supabase.co:5432/postgres?sslmode=require")
    exit(1)

# Ensure sslmode=require is present for Supabase
if "sslmode=" not in DATABASE_URL:
    separator = "&" if "?" in DATABASE_URL else "?"
    DATABASE_URL = f"{DATABASE_URL}{separator}sslmode=require"

try:
    # Connect to the database
    conn = psycopg2.connect(DATABASE_URL)
    cursor = conn.cursor()
    
    print("✓ Successfully connected to Supabase database!")
    print(f"Connection: {DATABASE_URL.split('@')[1]}\n")
    
    # Example 1: Get all tables
    cursor.execute("""
        SELECT table_name FROM information_schema.tables 
        WHERE table_schema = 'public'
    """)
    tables = cursor.fetchall()
    
    print("Tables in database:")
    for table in tables:
        print(f"  - {table[0]}")
    print()
    
    # Example 2: Query a specific table
    # Replace 'users' with your actual table name
    try:
        cursor.execute("SELECT * FROM users LIMIT 10")
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        
        print(f"Sample data from 'users' table ({len(rows)} records):")
        print(f"Columns: {', '.join(columns)}\n")
        
        for i, row in enumerate(rows, 1):
            print(f"Record {i}:")
            for col, val in zip(columns, row):
                print(f"  {col}: {val}")
            print()
            
    except psycopg2.Error as e:
        print(f"Note: Could not fetch 'users' table (table may not exist)")
        print(f"Error: {e}\n")
        print("Available tables are listed above. Update the table name in the script.")
    
    cursor.close()
    conn.close()
    
except psycopg2.Error as e:
    print(f"❌ Connection failed: {e}")
    print("\nMake sure:")
    print("1. DATABASE_URL is correct in your .env file")
    print("2. The password is correct")
    print("3. Your Supabase database is active")
