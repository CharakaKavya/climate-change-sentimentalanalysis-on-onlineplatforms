--CREATE DATABASE
CREATE DATABASE ClimateSentimentDB;
GO

-- USING DATABASE
USE ClimateSentimentDB;
GO

-- CREATE TABLE
CREATE TABLE sentiment_logs (
    id INT IDENTITY(1,1) PRIMARY KEY,
    text_input NVARCHAR(MAX),
    sentiment VARCHAR(20),
    score FLOAT,
    created_at DATETIME DEFAULT GETDATE()
);

--TO RETRIVE DATA FROM TABLE
SELECT * FROM sentiment_logs;


--DROP TABLE->COMPLETE TABLE
DROP TABLE sentiment_logs;

--TRUNCATE TABLE-> DELETE ONLY DATA IN TABLE
TRUNCATE TABLE sentiment_logs;

