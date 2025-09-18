<a name="readme-top"></a>

# 


CS 5580 ONL Fall 2025 24806
Assignments
🎯 Module 4 Assignment: Correlation and Regression
🎯 Module 4 Assignment: Correlation and Regression
Due: Sun Sep 21, 2025 11:59pm9/21/2025
Ungraded, 100 Possible Points100 Points Possible
Attempt
In Progress
NEXT UP: Submit Assignment
Unlimited Attempts Allowed

The data set that we will use in this assignment can be found at the following location: https://www.kaggle.com/jsphyg/weather-dataset-rattle-package

The unmodified zip file can also be found here for your convenience:

weather-dataset-rattle-package.zip

Download weather-dataset-rattle-package.zip

Overall goal:

    Seek to find insight into predicting rain.
    Test your theory out with a logistic regression.

Overview:

    Find out basic information about the file.
    Find correlations between different aspects of the data.
    Learn the basics of logistic regression.

 

NOTE: The feature "RainTomorrow" is the answer, not an input!

 
Basic Information

Display the following basic information:

    Print (to the console) the start to end of the time in days, months, and years.
    Print (to the console) the average MinTemp based on month (you should display 12 values).
    Display this information in a bar chart (or histogram) using the 'matplotlib' or 'plotly' package. (Documentation and examples: https://matplotlib.org/ and https://plotly.com/python/ )
    Answer the following questions (print to the console):
        How many unique cities are in the dataset?
        Print out the top five rainiest (highest average RainFall) cities.
    Print out at least five different univariate values (e.g. mean of Pressure9am, mode of Humidity, etc.). Print out at least five, but feel free to print out more. The most important point is to gain insight into the data.

 
Correlations
First Correlation

Answer the following question by printing out the correlation (show the correlation value in text) and showing a scatterplot (https://en.wikipedia.org/wiki/Scatter_plot ) for each:

What is the correlation between MinTemp and Rainfall?

Specifically do the following:

    Print out the following correlations:
        Pearson correlation
        Spearman correlation
    show the scatterplot in a graph (MinTemp and Rainfall),
    and answer the question (in the console) - use text to explain the relationship.

 
Second Correlation

What is the correlation matrix between cities (e.g. Albury) and Rainfall?

Whoa! That is way too much information!!

So, pick five cities of your choice (random sampling is fine) and display the resulting correlation matrix.

Then pick one of the cities and produce a scatterplot (of any one variable that you want and Rainfall) in a graph for that city.

Note that 'city' is categorical, not numerical.

Specifically do the following:

    Print out the correlation matrix for your five cities
    and answer the question (in the console) - use text to explain the relationships. Note that I want you to specifically address the five cities that you picked. Explain what the correlation matrix means.
    Also, pick the city with the highest correlation and produce a scatterplot (of any one variable that you want and Rainfall) in a graph for that city.

 

See the correlation pages in the modules for examples.

Feel free to do lots more correlations, visualizations, etc. to get a better idea of the data.

 
Logistic Regression

For your learning, please do Part 1 BEFORE Part 2 and Part 3.

I presume that the results of Part 1 will be different for most everyone, but Part 2 and Part 3 will be more similar (not necessarily the same).
Part 1:

Based on your research so far, create a logistic regression model that predicts RainTomorrow.

Do NOT use any feature selection (e.g. recursive feature elimination) nor dimensionality reduction (e.g. PCA or LDA) for this part!!

Report the following:

    Features that you used in your model.
    Accuracy of your model
    Confusion Matrix

 
Part 2:

Use Recursive Feature Elimination (RFE) to determine the best features to use in another model that predicts RainTomorrow.

Report the following:

    Top three features from RFE algorithm.
    Features that you used in your model (you can use any number you want).
    Accuracy of your model
    Confusion Matrix

 
Part 3:

Use PCA or LDA (figure out which one is better and only report on the better one) to use in another model that predicts RainTomorrow.

Report the following:

    Did you use PCA or LDA?
    What percentage of variance (e.g. 95%, 90%, etc.) or what number of components (n_components) did you use to maximize your accuracy?
    Accuracy of your model
    Confusion Matrix

 
Part 4:

Use any technique you can/want to (without plagiarism) to get the highest  accuracy possible.

 
What you will turn in

You will turn in your Python 3 script.
 
How it will be graded

Your Python 3 script will be a report. There will be no input from the user.

I will run your script and grade it against the rubric.

You can presume that the file weatherAUS.csv (from the zip file) will be in the same folder as your python3 script.
Correlation and Regression Rubric		
Correlation and Regression Rubric
Criteria	Ratings	Pts
Print (to the console) the start to end of the time in days, months, and years.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
Print (to the console) the average MinTemp based on month (you should display 12 values). Display this information in a bar chart (or histogram) using the 'matplotlib' package.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
Two questions: How many unique cities are in the dataset? Print out the top five rainiest (highest average RainFall) cities.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
Print out at least five different univariate values.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
What is the correlation between MinTemp and Rainfall? Specifically do the following: Print out the correlation (both Peason and Spearman), show the scatterplot in a graph, and answer the question (in the console) - use text to explain the relationship.
	
15 pts
Full Marks
0 pts
No Marks
	
/ 15 pts
Pick five cities of your choice. Specifically do the following: Print out the correlation matrix for your five cities and answer the question (in the console) - use text to explain the relationships. Note that I want you to specifically address the five cities that you picked. Explain what the correlation matrix means. Also pick the city with the highest correlation and produce a scatterplot in a graph for that city.
	
15 pts
Full Marks
0 pts
No Marks
	
/ 15 pts
Part 1: Based on your research so far, create a logistical regression model that predicts RainTomorrow. Report the following: Features that you used in your model, Accuracy of your model, and Confusion Matrix.
	
12 pts
Full Marks
0 pts
No Marks
	
/ 12 pts
Part 2: Use RFE (Recursive Feature Elimination) to determine the best features to use in another model that predicts RainTomorrow. Report the following: Top 3 features from RFE, features that you used in your model, Accuracy of your model, and Confusion Matrix.
	
13 pts
Full Marks
0 pts
No Marks
	
/ 13 pts
Part 3: Use PCA or LDA to determine the best features to use in another model that predicts RainTomorrow. Report the following: Did you use PCA or LDA, what percentage of variance did you use, Accuracy of your model, and Confusion Matrix.
	
13 pts
Full Marks
0 pts
No Marks
	
/ 13 pts
Part 4: Report the following: Features that you used in your model, Accuracy of your model, and Confusion Matrix.
	
12 pts
Full Marks
0 pts
No Marks
	
/ 12 pts
Total Points: 0

Choose a submission type
Choose a file to uploadFile permitted: PY
or
 


--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Souce Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bellKevin.me) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

<p align="right"><a href="#readme-top">back to top</a></p>
