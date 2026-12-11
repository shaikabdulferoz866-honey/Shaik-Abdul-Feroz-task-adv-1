-- Run on outputs/demo/sales.sqlite (or outputs/real/sales.sqlite).
SELECT Region, SUM(Sales) AS sales, SUM(Profit) AS profit FROM sales GROUP BY Region ORDER BY sales DESC;
SELECT Category, SUM(Sales) AS sales, SUM(Quantity) AS units FROM sales GROUP BY Category ORDER BY sales DESC;
SELECT Month, SUM(Sales) AS sales FROM sales GROUP BY Month ORDER BY Month;
SELECT Product, SUM(Sales) AS sales FROM sales GROUP BY Product ORDER BY sales DESC LIMIT 10;
